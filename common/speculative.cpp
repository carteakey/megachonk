#include "speculative.h"
#include "../src/chonk/chonk-tree.h"
#include "../src/chonk/chonk-runtime.h"
#include "../src/chonk/dflash2-nemo.h"
#include "../src/chonk/suffix-anchor.h"
#include "chonk-draft-policy.h"
#include "chonk_suffix_hybrid.h"
#include "chonk-suffix-patterns.h"
#include "ggml-chonk-sm86-router.cuh"

#include "common.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "../src/chonk/chonk-ext.h"
#include "../src/llama-ext.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "chonk-ngram-mod.h"
#include "sampling.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <cinttypes>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

// Rebuild seq_id's draft sampler at the target's temperature: rejection weighs q against p, so
// both have to sample alike. Only temp and seed carry over; the draft keeps its own top_k.
static void spec_retune(
        std::vector<common_sampler_ptr> & smpls,
        std::vector<common_params_sampling> & cfg,
        const llama_model * model,
        llama_seq_id seq_id,
        float temp,
        uint32_t seed) {
    if (cfg.size() != smpls.size()) {
        const size_t n_old = cfg.size();
        cfg.resize(smpls.size());

        // the initial sampler has no temperature, so no request may match the cache and skip a rebuild
        for (size_t i = n_old; i < cfg.size(); ++i) {
            cfg[i].temp = NAN;
        }
    }

    auto & cur = cfg[seq_id];

    if (cur.temp == temp && cur.seed == seed) {
        return;
    }

    cur.temp = temp;
    cur.seed = seed;

    common_params_sampling sparams;
    sparams.no_perf  = false;
    sparams.top_k    = 10;
    sparams.temp     = cur.temp;
    // must be explicit, the default reseeds at random; mixed so it differs from the target's
    sparams.seed     = cur.seed == LLAMA_DEFAULT_SEED ? cur.seed : cur.seed ^ 0x85ebca6bu;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };

    smpls[seq_id].reset(common_sampler_init(model, sparams));
}

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",           COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",   COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",   COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",      COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",   COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",   COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dflash2",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
    {"draft-lilicorr", COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR},
    {"draft-dfly21",   COMMON_SPECULATIVE_TYPE_DRAFT_DFLY21},
    {"draft-dfly2",    COMMON_SPECULATIVE_TYPE_DRAFT_DFLY21},
    {"ngram-simple",   COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v",  COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",      COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

common_speculative_draft_geometry common_speculative_draft_dflash2_geometry(
        bool full_block, int32_t n_max, int32_t block_size, int64_t pos0, int64_t n_ctx) {
    if (!full_block) {
        return { n_max + 1, n_max, true };
    }
    const int32_t n_verify = std::max(0, std::min(n_max, block_size - 1));
    const bool fits = block_size > 0 && pos0 + (int64_t) block_size <= n_ctx;
    return { block_size, n_verify, fits };
}

static bool common_speculative_type_is_dflash_family(common_speculative_type type) {
    return type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
           type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
           type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
           type == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
}

static bool common_speculative_type_supports_full_block(common_speculative_type type) {
    return type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
}

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens   = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens   = 0; // number of tokens accepted by the target model.
    size_t n_trunc_drafts = 0; // number of drafts truncated by n_max, verify cap, or bucketing.
    size_t n_trunc_tokens = 0; // total raw draft tokens removed by truncation/bucketing.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    // opt-in LLAMA_CHONK_PROFILE=1 per-call scratch
    int32_t prof_draft_forwards   = 0;
    int32_t prof_catchup_rows     = 0;
    int32_t prof_catchup_forwards = 0;
    int32_t prof_state_h2d_rows   = 0;
    int32_t prof_state_d2h_rows   = 0;
    int32_t prof_state_get_calls  = 0;
    int32_t prof_state_set_calls  = 0;
    bool    prof_dev_rows         = false;
    bool    prof_ngram_reset      = false;
    bool    fixed_verify          = false; // cold MTP already chose a legal seed-inclusive bucket

    // picks the source and the width of a round when an adaptive flag is on, one sequence only
    std::optional<chonk::DraftPolicy> policy;
    chonk::DraftDecision round; // of the policy, with the tokens that are really verified
    int32_t n_learn = 0;        // accepted tokens of the draft without the correction of a replay, see chonk::draft_accepted

    void learn() {
        if (policy) {
            policy->observe(round, n_learn);
        }
        round = {};
    }

    static bool chonk_prof_enabled() {
        static const bool on = []() {
            const char * env = std::getenv("LLAMA_CHONK_PROFILE");
            return env != nullptr && std::strcmp(env, "1") == 0;
        }();
        return on;
    }

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const common_batch & batch) = 0;

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // (optional) notify implementation when its draft output is truncated after draft()
    virtual void on_draft_truncated(llama_seq_id /*seq_id*/, size_t n_draft) {
        round.width = std::min(round.width, (int32_t) n_draft);
    }

    // (optional) append implementation-specific counters to common_speculative_print_stats()
    virtual std::string extra_stats() const { return ""; }

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;

    // zero row at the draft input width, stands in for target embeddings the draft cannot read
    std::vector<float> zeros;
    bool zeros_warned = false; // the substitution is reported once

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }

        zeros.assign(llama_model_n_embd_inp(llama_get_model(ctx_dft)), 0.0f);

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
    }

    bool process(const common_batch & batch_in) override {
        auto * ctx_dft = params.ctx_dft;

        // copy the entries to a batch owned by the draft context, only the last token is output
        batch.clear();
        const int32_t n_tokens = batch_in.size();
        for (int32_t k = 0; k < n_tokens; ++k) {
            const auto & t = batch_in.tokens[k];
            const bool output = k == n_tokens - 1;
            if (t.id != LLAMA_TOKEN_NULL) {
                const int32_t idx = batch.add(t.id, t.pos[0], t.seq_id, output);
                if (t.embd.data) {
                    batch.set_embd(idx, t.embd);
                }
            } else {
                // mtmd input is projected by the target encoder, a draft with a different width cannot read it
                // it gets zeros instead, keeping its positions contiguous
                // ref: https://github.com/ggml-org/llama.cpp/pull/29385#discussion_r4124743243
                const size_t n_embd = t.embd.n_rows * t.embd.n_embd;
                const bool same_width = n_embd == zeros.size();
                if (!same_width && !zeros_warned) {
                    SPC_WRN("target embeddings of size %zu do not fit the draft input width %zu, "
                            "the draft receives zero rows for them and drafts after multimodal input will be poor\n",
                            n_embd, zeros.size());
                    zeros_warned = true;
                }
                const llama_embd embd = same_width ? t.embd : llama_embd{ zeros.data(), 1, zeros.size() };
                batch.add_embd(embd, t.pos.data(), t.seq_id, output);
            }
        }

        if (batch.size() == 0) {
            return true;
        }

        const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                batch.add(id, dp.pos0 + i + 1, seq_id, true);
            }

            if (batch.size() == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch - it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  +  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     +  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N x n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;     // decoder input, (token, g_embd) pairs
    common_batch batch_enc; // encoder input, built from the extracted target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] - pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] - number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);

        batch     = common_batch(ctx_dft);
        batch_enc = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() || batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_process() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            // the per-token encoder does not use positions, generate placeholder ones from the memory state
            batch_enc.clear();
            llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) + 1;
            for (int32_t j = 0; j < n_chunk; ++j) {
                batch_enc.add_embd({ features_buf.data() + (size_t) (i + j) * n_embd_enc, 1, (size_t) n_embd_enc }, &pos, 0, true);
                pos++;
            }

            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_ENCODE, batch_enc.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge - when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop - for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state - stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        batch.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge - complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.tokens[beg].pos[0]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    const int32_t idx = batch.add(batch_in.tokens[beg].id, pending_pos, seq_id, /*output=*/ false);
                    batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                const int32_t idx = batch.add(batch_in.tokens[k + 1].id, batch_in.tokens[k].pos[0], seq_id, /*output=*/ false);
                batch.set_embd(idx, { g_embd + (size_t) k * n_embd_dec, 1, (size_t) n_embd_dec });
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.tokens[beg].pos[0];
            pending_pos_last[seq_id] = batch_in.tokens[end].pos[0];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.size() > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.size(), (int) batch_in.tokens[0].pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            const int32_t idx = batch.add(dp.id_last, pending_pos_last[seq_id], seq_id, true);
            batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
        }

        if (batch.size() == 0) {
            return;
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const int32_t idx = batch.add(id, pending_pos_last[seq_id] + (i + 1), seq_id, true);
                batch.set_embd(idx, { prenorm, 1, (size_t) n_embd_dec });
            }

            if (batch.size() == 0) {
                break;
            }

            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }
};

// DFlash: block-diffusion drafting with a draft-side KV cache injection
struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;        // noise tokens
    common_batch batch_inject; // target features for KV cache injection

    std::vector<float> features_buf; // [n_chunk, n_embd_enc] gathered target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    // DFlash2: keep the trained block geometry and truncate only the returned draft prefix (default: off)
    bool use_full_block = false;

    // block-internal attention
    bool causal_attn = false;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // inject target features from the target's device buffer instead of host copies (env LLAMA_DFLASH_DEV=0 disables)
    bool use_dev_features = false;

    // when positive, use SWA Bounded Replay
    // ref: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf
    int32_t swa_bound = 0;

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
    {
        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most block_size-1 draft tokens
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ true,
        });
    }

protected:
    // what init() sets up, per draft type
    struct dflash_options {
        int32_t n_draft_max;      // longest draft a block yields, n_max and n_min are clamped to it
        bool    backend_sampling; // the block logits can be sampled on the backend
        bool    dev_features;     // the target features can come from the target's device buffer
        bool    nextn_masked;     // h_nextn is only read at the output rows
    };

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        use_full_block = this->params.full_block && common_speculative_type_supports_full_block(type);
        if (this->params.full_block && !use_full_block) {
            if (type == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR) {
                LOG_INF("%s: --spec-draft-full-block: draft-lilicorr already decodes the full draft block\n", __func__);
            } else {
                LOG_WRN("%s: --spec-draft-full-block is only supported by DFlash2 draft models; '%s' keeps its baseline block geometry\n",
                        __func__, common_speculative_type_to_str(type).c_str());
            }
        }

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u\n", __func__,
                block_size, mask_token_id, target_layer_ids_n);
    }

    void init(const dflash_options & opt) {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const llama_model * model_dft = llama_get_model(ctx_dft);

        const int32_t n_swa_dft = llama_model_n_swa(model_dft);

        {
            const bool is_swa_bounded = n_swa_dft > 1 && llama_model_meta_val_str(model_dft, "dflash.hyper_connection.count", nullptr, 0) >= 0;
            if (is_swa_bounded) {
                GGML_ASSERT(llama_model_n_layer(model_dft) == llama_model_n_layer_swa(model_dft));
                swa_bound = n_swa_dft - 1 + (int32_t) llama_n_rs_seq(ctx_tgt);
            }
        }

        const int32_t n_draft_max = opt.n_draft_max;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;

        batch        = common_batch(ctx_dft);
        batch_inject = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && opt.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }

        // the hidden state the draft was trained on: the layer input (default) or the attention input
        {
            char tap[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.target_feature_tap", tap, sizeof(tap)) >= 0 &&
                std::strcmp(tap, "layer_input") != 0) {
                if (std::strcmp(tap, "attn_input") != 0) {
                    throw std::runtime_error(std::string("DFlash: unknown target_feature_tap: ") + tap);
                }
                if (!llama_set_embeddings_layer_inp_attn(ctx_tgt, true)) {
                    throw std::runtime_error("DFlash: the draft reads the attention input, which this target does not expose");
                }
            }
        }

        // the device buffer keeps layers in ascending id order, the fc input expects target_layer_ids order
        {
            const char * env = getenv("LLAMA_DFLASH_DEV");
            const bool ascending = std::adjacent_find(target_layer_ids, target_layer_ids + target_layer_ids_n,
                    [](int32_t a, int32_t b) { return a >= b; }) == target_layer_ids + target_layer_ids_n;

            use_dev_features = opt.dev_features && ascending && (env == nullptr || atoi(env) != 0);
            if (use_dev_features) {
                llama_set_embeddings_layer_inp_dev(ctx_tgt, true);
                use_dev_features = llama_supports_embd_row(ctx_dft);
                if (!use_dev_features) {
                    llama_set_embeddings_layer_inp_dev(ctx_tgt, false);
                }
            }
            LOG_INF("%s: DFlash target features via %s\n", __func__, use_dev_features ? "device buffer" : "host copies");
        }

        llama_set_embeddings_nextn(ctx_dft, true, opt.nextn_masked);
        llama_set_causal_attn(ctx_dft, causal_attn); // DFlash needs non-causal attention unless the model says otherwise
    }

    // LiliCorr and the Inkling2 DSpark keep context features from h_nextn; the other heads only need the KV cache
    // called after the injection of a chunk, while h_nextn still holds the context features of batch_inject
    virtual void store_context_features(llama_seq_id /*seq_id*/, int32_t /*n_chunk*/) {}

public:
    ~common_speculative_impl_draft_dflash() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // embeddings are injected too, except the pinned ones skipped below.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.has_token();
        const bool has_embeddings = batch_in.has_embd();
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            // an M-RoPE image pins all its rows to one position, so a windowed draft
            // cache cannot free cells for it - skip it, the draft can jump over the gap
            const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
            if (has_embeddings && n_rows > 1 && pos_pinned) {
                continue;
            }

            int32_t start_offset = 0;
            if (swa_bound > 0) {
                const llama_pos pos_max = batch_in.tokens[i_batch_end[seq_id]].pos[0];
                start_offset = n_rows;
                while (start_offset > 0 &&
                        (int64_t) pos_max - (int64_t) batch_in.tokens[i_batch_beg[seq_id] + start_offset - 1].pos[0] < swa_bound) {
                    --start_offset;
                }
                if (start_offset > 0) {
                    const llama_pos p_first = batch_in.tokens[i_batch_beg[seq_id] + start_offset].pos[0];
                    const llama_pos p_last  = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                    if (p_last >= 0 && p_first != p_last + 1) {
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                    }
                }
            }
            for (int32_t offset = start_offset; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                if (use_dev_features) {
                    // the features are the target batch rows in the target's device buffer
                    batch_inject.clear();
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t   row        = i_batch_beg[seq_id] + offset + i;
                        const llama_pos p          = batch_in.tokens[row].pos[0];
                        const llama_pos pos_arr[4] = { p, p, p, 0 };
                        batch_inject.add_embd_row(row, pos_arr, seq_id, false);
                    }

                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                    if (rc != 0) {
                        LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                                __func__, rc, (int) n_chunk, (int) offset);
                        return false;
                    }
                    store_context_features(seq_id, n_chunk);
                    continue;
                }

                // gather target features per extract layer; the fused decode encodes and
                // injects them into the K/V cache at the target positions
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) (i_batch_beg[seq_id] + offset + i) * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const llama_pos p = batch_in.tokens[i_batch_beg[seq_id] + offset + i].pos[0];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
                store_context_features(seq_id, n_chunk);
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = std::min(params.n_max, block_size - 1);
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                common_sampler_sample(smpl, ctx_dft, beg + i, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                if (cur_p->data[0].p < params.p_min) {
                    break;
                }

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

// DSpark: a semi-autoregressive Markov head (+ Confidence head) on the block, anchor-first block layout
struct common_speculative_impl_draft_dspark final : public common_speculative_impl_draft_dflash {
    // bonus anchor (SpecForge exports) when false: slot 0 is a bonus token, not a prediction slot
    bool sample_from_anchor = true;

    // the Markov head reads the context state of the last committed token (Inkling2 f_rnn)
    // it comes back from the injection as h_nextn, kept for the last ctx_rows positions of each sequence
    bool has_markov_context = false;
    size_t ctx_rows = 0;
    std::vector<float>     ctx_embd;
    std::vector<llama_pos> ctx_pos;

    // per-token state of the block tokens, n_embd_dec wide: the context state on the anchor row, [uniform | 1/temp] on the draft rows, see llama_batch_ext_select_n_embd_state
    // with probabilistic drafting the graph draws each block token from it and returns [token, k, ids, probs] in h_nextn
    std::vector<float>        block_state;
    std::vector<std::mt19937> draw_rng;
    std::vector<int64_t>      draw_seed; // the seed each generator was last seeded with (-1: reseed)

    common_speculative_impl_draft_dspark(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        const llama_model * model_dft = llama_get_model(this->params.ctx_dft);

        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.has_markov_context", buf, sizeof(buf)) >= 0) {
                has_markov_context = std::strcmp(buf, "true") == 0;
            }
        }

        if (has_markov_context) {
            ctx_rows = (size_t) block_size + 1;
            ctx_embd.resize((size_t) n_seq * ctx_rows * (size_t) n_embd_dec);
            ctx_pos.assign((size_t) n_seq * ctx_rows, -1);
            block_state.reserve((size_t) n_seq * block_size * n_embd_dec);
            draw_rng.resize(n_seq);
            draw_seed.assign(n_seq, -1);
        }

        if (this->params.p_min > 0.0f) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
            }
        }

        LOG_INF("%s: - sample_from_anchor=%s, has_markov_context=%s\n", __func__,
                sample_from_anchor ? "true" : "false", has_markov_context ? "true" : "false");

        // anchor-first DSpark yields a full block_size draft tokens
        // the context state is read back from h_nextn at every injected row
        // the markov context head returns its draft tokens in h_nextn, so its block logits are not sampled
        init({
            /* .n_draft_max      = */ sample_from_anchor ? block_size : block_size - 1,
            /* .backend_sampling = */ !has_markov_context,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ !has_markov_context,
        });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        if (!has_markov_context) {
            return;
        }
        const float * state = llama_get_embeddings_nextn(params.ctx_dft);
        if (!state) {
            return;
        }
        const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
        for (int32_t i = 0; i < n_chunk; ++i) {
            const llama_pos pos = batch_inject.tokens[i].pos[0];
            if (pos < pos_min) {
                continue;
            }
            const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
            std::memcpy(ctx_embd.data() + slot * (size_t) n_embd_dec, state + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
            ctx_pos[slot] = pos;
        }
    }

    // context state of the token before the block, nullptr if it was not injected
    const float * get_context_state(llama_seq_id seq_id, llama_pos pos) const {
        if (pos < 0) {
            return nullptr;
        }
        const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
        return ctx_pos[slot] == pos ? ctx_embd.data() + slot * (size_t) n_embd_dec : nullptr;
    }

public:
    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // the markov context draws: reseed per request rather than per round, or two identical requests differ
        if (has_markov_context && seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            draw_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);
        std::vector<bool>    sampled    (n_seq,  false);

        block_state.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            // the Markov head reads the context state of the token before the block, no draft without it
            const float * state = has_markov_context ? get_context_state(seq_id, dp.pos0 - 1) : nullptr;
            if (has_markov_context && !state) {
                continue;
            }

            // the graph draws the block at the target's temperature, the verifier then does rejection sampling with q
            sampled[seq_id] = has_markov_context && params.probabilistic && dp.result_q && dp.temp > 0.0f && std::isfinite(dp.temp);
            if (sampled[seq_id] && draw_seed[seq_id] != dp.seed) {
                draw_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                draw_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + (sample_from_anchor ? 0 : 1);

            // all blocks share one decode: a block that does not fit in the draft context fails every sequence's draft
            if ((uint64_t) dp.pos0 + n_block_tokens > llama_n_ctx_seq(ctx_dft)) {
                continue;
            }

            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, !has_markov_context);
                if (state) {
                    // reserved up front, so the views of the earlier tokens stay valid
                    GGML_ASSERT(block_state.size() + n_embd_dec <= block_state.capacity());
                    float * row = block_state.data() + block_state.size();
                    if (i == 0) {
                        block_state.insert(block_state.end(), state, state + n_embd_dec);
                    } else {
                        block_state.resize(block_state.size() + n_embd_dec, 0.0f);
                        if (sampled[seq_id]) {
                            // u in [0, 1): a draw in double can round up to 1 in float
                            const float u = (float) std::uniform_real_distribution<double>(0.0, 1.0)(draw_rng[seq_id]);
                            row[0] = std::min(u, std::nextafter(1.0f, 0.0f));
                            row[1] = 1.0f / dp.temp;
                        }
                    }
                    batch.set_embd_state(idx, { row, 1, (size_t) n_embd_dec });
                }
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // bonus-anchor drafts read the mask positions only, like DFlash
            const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;

            if (sampled[seq_id]) {
                // the tokens the graph drew, and the distribution q each one was drawn from
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const float * row = draws + (size_t) (beg + i) * n_embd_dec;
                    const int32_t n_cand = (int32_t) row[1];

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(n_cand);
                    for (int32_t k = 0; k < n_cand; ++k) {
                        const float p = row[2 + n_cand + k];
                        q.push_back({ (llama_token) row[2 + k], std::log(p), p });
                    }
                    result.push_back((llama_token) row[0]);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                    dp.result_q->clear();
                }
                continue;
            } else if (has_markov_context) {
                // greedy drafts: the tokens the graph drew (argmax), read from h_nextn
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    result.push_back((llama_token) draws[(size_t) (beg + i) * n_embd_dec]);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                }
                continue;
            }

            // DSpark: read from the first draft slot, truncate below the confidence threshold
            const float * conf = params.p_min > 0.0f ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
            for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                const int32_t idx = beg + i;

                if (conf && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                    break;
                }

                common_sampler_sample(smpl, ctx_dft, idx, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};

// DFlash2: walks the lattice of the selector over the top-k candidates of the block
struct common_speculative_impl_draft_dflash2 final : public common_speculative_impl_draft_dflash {
    int32_t selector_top_k = 0;

    // probabilistic drafting: one generator per sequence and the seed it was last seeded with (-1: reseed)
    std::vector<std::mt19937> dflash2_rng;
    std::vector<int64_t>      dflash2_seed;

    common_speculative_impl_draft_dflash2(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)
    {
        selector_top_k = llama_model_dflash_selector_top_k(llama_get_model(this->params.ctx_dft));
        dflash2_rng.resize(n_seq);
        dflash2_seed.assign(n_seq, -1);

        const bool allow_chain2 = []() {
            const char * env = std::getenv("CHONK_DFLASH2_CHAIN2");
            return env != nullptr && std::strcmp(env, "1") == 0;
        }();

        // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits
        init({
            /* .n_draft_max      = */ allow_chain2 ? 2 * (block_size - 1) : (block_size - 1),
            /* .backend_sampling = */ false,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ false,
        });
        if (use_full_block) {
            LOG_INF("%s: full-block draft geometry: block_size=%d, max returned prefix=%d\n",
                    __func__, block_size, this->params.n_max);
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            // reseed per request rather than per round, or two identical requests differ
            dflash2_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_verify   (n_seq,  0);
        std::vector<int32_t> seq_n_max  (n_seq,  0);

        const int64_t n_ctx = (int64_t) llama_n_ctx_seq(ctx_dft);
        const int32_t selector_prefix_cap = (n_seq == 1) ? chonk_dflash2::selector_prefix_cap_from_env() : 0;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            int32_t n_max_req = params.n_max;
            if (dp.n_max > 0) {
                n_max_req = std::min(n_max_req, dp.n_max);
            }
            if (selector_prefix_cap > 0) {
                n_max_req = std::min(n_max_req, selector_prefix_cap);
            }
            seq_n_max[seq_id] = n_max_req;

            const int32_t n_max_block = std::min(n_max_req, block_size - 1);
            const auto geometry = common_speculative_draft_dflash2_geometry(
                    use_full_block, n_max_block, block_size, (int64_t) dp.pos0, n_ctx);
            if (!geometry.fits || geometry.n_verify_tokens <= 0 ||
                    (int64_t) dp.pos0 + (int64_t) geometry.n_block_tokens > n_ctx) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            i_block_beg[seq_id] = batch.size();
            n_verify   [seq_id] = geometry.n_verify_tokens;
            for (int32_t i = 0; i < geometry.n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg             = i_block_beg[seq_id];
            const int32_t n_verify_tokens = n_verify[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");

            // DFlash2 can instead sample each step and hand q to the verifier for rejection sampling
            const bool sample = params.probabilistic && dp.result_q;

            // greedy keeps temperature 1, sampling uses the target's
            const float temp = sample ? dp.temp : 1.0f;

            if (sample && dflash2_seed[seq_id] != dp.seed) {
                dflash2_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                dflash2_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            std::vector<float>   probs;
            std::vector<int32_t> sorted_idx;

            static const bool use_bellman = []() {
                const char * env = std::getenv("CHONK_DFLASH2_BELLMAN");
                return env != nullptr && std::strcmp(env, "1") == 0;
            }();
            static const bool use_hybrid = []() {
                const char * env = std::getenv("CHONK_DFLASH2_HYBRID");
                return env != nullptr && std::strcmp(env, "1") == 0;
            }();
            static const bool use_chain2 = []() {
                const char * env = std::getenv("CHONK_DFLASH2_CHAIN2");
                return env != nullptr && std::strcmp(env, "1") == 0;
            }();
            static const float chain2_thresh = []() {
                const char * env = std::getenv("CHONK_DFLASH2_CHAIN2_THRESH");
                return env ? (float) std::atof(env) : 0.45f;
            }();
            static const float hybrid_base_ms = []() {
                const char * env = std::getenv("CHONK_DFLASH2_HYBRID_BASE_MS");
                return env ? (float) std::atof(env) : 4.6f;
            }();
            static const float hybrid_slope_ms = []() {
                const char * env = std::getenv("CHONK_DFLASH2_HYBRID_SLOPE_MS");
                return env ? (float) std::atof(env) : 0.45f;
            }();

            const int32_t L = n_verify_tokens;
            const int32_t top_k = selector_top_k;

            if (!sample && L > 0 && top_k > 0 && top_k <= 64 && L <= 32 && (use_bellman || use_hybrid || use_chain2)) {
                static bool logged_dflash2_opt = false;
                if (!logged_dflash2_opt) {
                    logged_dflash2_opt = true;
                    SPC_INF("CHONK DFlash-2 active: bellman=%d hybrid=%d chain2=%d(th=%.2f) (base=%.2fms slope=%.2fms top_k=%d L=%d n_max=%d, 0.000 KLD)\n",
                            (int) use_bellman, (int) use_hybrid, (int) use_chain2, chain2_thresh,
                            hybrid_base_ms, hybrid_slope_ms, top_k, L, params.n_max);
                }

                auto decode_lattice_block = [&](const float * lat_base, int32_t lat_beg, int32_t len,
                        llama_token * out_toks, float * out_p) -> int32_t {
                    if (use_bellman && params.p_min <= 0.0f) {
                        std::vector<float> P((size_t) len * (size_t) top_k * (size_t) top_k, 0.0f);
                        for (int32_t i = 0; i < len; ++i) {
                            const float * row = lat_base + (size_t) (lat_beg + 1 + i) * n_embd_dec;
                            const int32_t n_prev = (i == 0) ? 1 : top_k;
                            for (int32_t p = 0; p < n_prev; ++p) {
                                const float * scores = row + top_k + (size_t) p * top_k;
                                float max_s = scores[0];
                                for (int32_t k = 1; k < top_k; ++k) {
                                    if (scores[k] > max_s) max_s = scores[k];
                                }
                                float sum = 0.0f;
                                float * dst = P.data() + ((size_t) i * top_k + (size_t) p) * top_k;
                                for (int32_t k = 0; k < top_k; ++k) {
                                    dst[k] = std::exp(scores[k] - max_s);
                                    sum += dst[k];
                                }
                                const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
                                for (int32_t k = 0; k < top_k; ++k) {
                                    dst[k] *= inv;
                                }
                            }
                        }

                        std::vector<float> V_next((size_t) top_k, 0.0f);
                        std::vector<float> V_curr((size_t) top_k, 0.0f);
                        std::vector<int32_t> choice((size_t) len * (size_t) top_k, 0);

                        for (int32_t i = len - 1; i >= 0; --i) {
                            const int32_t n_prev = (i == 0) ? 1 : top_k;
                            for (int32_t p = 0; p < n_prev; ++p) {
                                const float * pk = P.data() + ((size_t) i * top_k + (size_t) p) * top_k;
                                float best_v = -1.0f;
                                int32_t best_k = 0;
                                for (int32_t k = 0; k < top_k; ++k) {
                                    const float val = pk[k] * (1.0f + (i + 1 < len ? V_next[(size_t) k] : 0.0f));
                                    if (val > best_v) {
                                        best_v = val;
                                        best_k = k;
                                    }
                                }
                                V_curr[(size_t) p] = best_v;
                                choice[(size_t) i * top_k + (size_t) p] = best_k;
                            }
                            V_next.swap(V_curr);
                        }

                        int32_t prev = 0;
                        for (int32_t i = 0; i < len; ++i) {
                            const int32_t k = choice[(size_t) i * top_k + (size_t) prev];
                            const float * row = lat_base + (size_t) (lat_beg + 1 + i) * n_embd_dec;
                            out_toks[i] = (llama_token) row[k];
                            out_p[i] = P[((size_t) i * top_k + (size_t) prev) * top_k + (size_t) k];
                            prev = k;
                        }
                        return len;
                    }

                    int32_t prev = 0;
                    int32_t got = 0;
                    for (int32_t i = 0; i < len; ++i) {
                        const float * row = lat_base + (size_t) (lat_beg + 1 + i) * n_embd_dec;
                        const float * scores = row + top_k + (size_t) prev * top_k;
                        const int32_t best_k = (int32_t) std::distance(scores, std::max_element(scores, scores + top_k));
                        float sum = 0.0f;
                        for (int32_t k = 0; k < top_k; ++k) {
                            sum += std::exp(scores[k] - scores[best_k]);
                        }
                        const float prob = sum > 0.0f ? (1.0f / sum) : 0.0f;
                        if (params.p_min > 0.0f && prob < params.p_min) {
                            break;
                        }
                        out_toks[i] = (llama_token) row[best_k];
                        out_p[i] = prob;
                        prev = best_k;
                        got = i + 1;
                    }
                    return got;
                };

                llama_token cand_toks[32] = {};
                float       step_p[32]    = {};
                int32_t     chosen_len    = decode_lattice_block(lattice, beg, L, cand_toks, step_p);

                // Opt-in 2-pass chained DFlash-2 (7 + 7 = 14 proposals) on high-confidence rounds (B=1 greedy, stateless KV)
                const int32_t chain_cap = seq_n_max[seq_id];
                if (use_chain2 && n_seq == 1 && chain_cap > block_size - 1 && chosen_len == block_size - 1) {
                    const float tail_conf = chosen_len >= 2
                        ? step_p[chosen_len - 2] * step_p[chosen_len - 1]
                        : step_p[chosen_len - 1];
                    const int32_t pass2_n_draft = std::min(std::min(chain_cap - chosen_len, block_size - 1), 32 - chosen_len);
                    const int32_t pos2 = (int32_t) dp.pos0 + chosen_len;
                    const auto pass2_geo = common_speculative_draft_dflash2_geometry(
                            use_full_block, pass2_n_draft, block_size, (int64_t) pos2, n_ctx);
                    if (tail_conf >= chain2_thresh && pass2_geo.fits && pass2_geo.n_verify_tokens > 0 &&
                            (int64_t) pos2 + pass2_geo.n_block_tokens <= n_ctx) {
                        batch.clear();
                        for (int32_t j = 0; j < pass2_geo.n_block_tokens; ++j) {
                            batch.add(j == 0 ? cand_toks[chosen_len - 1] : mask_token_id, pos2 + j, seq_id, false);
                        }
                        if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0) {
                            const float * lat2 = llama_get_embeddings_nextn(ctx_dft);
                            if (lat2 != nullptr) {
                                const int32_t got2 = decode_lattice_block(lat2, 0, pass2_geo.n_verify_tokens,
                                        cand_toks + chosen_len, step_p + chosen_len);
                                chosen_len += got2;
                            }
                        }
                    }
                }

                if (use_hybrid && chosen_len > 1) {
                    // Bucketed HybridSpec verify-length selection (small CUDA Graph bucket set)
                    int32_t buckets[5];
                    int32_t nb = 0;
                    auto add_b = [&](int32_t b) {
                        if (b >= std::max<int32_t>(1, params.n_min) && b <= chosen_len) {
                            for (int32_t j = 0; j < nb; ++j) if (buckets[j] == b) return;
                            buckets[nb++] = b;
                        }
                    };
                    add_b(3);
                    add_b(5);
                    add_b(7);
                    if (chosen_len > 7) {
                        add_b(11);
                        add_b(chosen_len);
                    } else {
                        add_b(chosen_len);
                    }

                    float best_rate = -1.0f;
                    int32_t best_m = chosen_len;
                    for (int32_t bi = 0; bi < nb; ++bi) {
                        const int32_t m = buckets[bi];
                        float expected_toks = 1.0f;
                        float prod = 1.0f;
                        for (int32_t j = 0; j < m; ++j) {
                            prod *= step_p[j];
                            expected_toks += prod;
                        }
                        const float t_ms = hybrid_base_ms + hybrid_slope_ms * (float) m;
                        const float rate = expected_toks / std::max(0.1f, t_ms);
                        if (rate > best_rate) {
                            best_rate = rate;
                            best_m = m;
                        }
                    }
                    chosen_len = best_m;
                }

                for (int32_t i = 0; i < chosen_len; ++i) {
                    result.push_back(cand_toks[i]);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                }
                continue;
            }

            int32_t predecessor = 0;
            for (int32_t i = 1; i <= n_verify_tokens; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = selector_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f || sample) {
                    // softmax(scores / temp) at the argmax, i.e. 1 / sum(exp((s_k - s_max) / temp))
                    probs.resize(top_k);
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] = std::exp((scores[k] - scores[predecessor]) / temp);
                        sum += probs[k];
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] /= sum;
                    }
                }
                if (sample) {
                    // ggml_top_k leaves candidates unordered, so walk them by token id to keep a seed's draft stable
                    sorted_idx.resize(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        sorted_idx[k] = k;
                    }
                    std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int32_t a, int32_t b) { return row[a] < row[b]; });

                    // a round-off overshoot keeps the argmax, which has q > 0
                    double u = std::uniform_real_distribution<double>(0.0, 1.0)(dflash2_rng[seq_id]);
                    for (const int32_t k : sorted_idx) {
                        u -= probs[k];
                        if (u < 0.0) {
                            predecessor = k;
                            break;
                        }
                    }

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        q.push_back({ (llama_token) row[k], scores[k], probs[k] });
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                if (sample) {
                    dp.result_q->clear();
                }
            }
        }
    }
};

// LiliCorr: walks the lattice of the scorer over the top-k candidates of the block, which reads the
// context features of the anchor; they come back from the injection and are kept per sequence
struct common_speculative_impl_draft_lilicorr final : public common_speculative_impl_draft_dflash {
    int32_t lilicorr_top_k = 0;

    // context features of the last lilicorr_rows positions of each sequence, indexed by position
    size_t lilicorr_rows = 0;
    std::vector<float> lilicorr_embd;
    std::vector<llama_pos> lilicorr_pos;

    common_speculative_impl_draft_lilicorr(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR)
    {
        char lilicorr_meta[32] = {};
        lilicorr_top_k = llama_model_meta_val_str(llama_get_model(this->params.ctx_dft), "lilicorr.candidate_topk", lilicorr_meta, sizeof(lilicorr_meta)) >= 0
                ? std::atoi(lilicorr_meta) : 0;
        lilicorr_rows = (size_t) block_size + 1;
        const size_t lilicorr_slots = (size_t) n_seq * lilicorr_rows;
        lilicorr_embd.resize(lilicorr_slots * (size_t) n_embd_dec);
        lilicorr_pos.assign(lilicorr_slots, -1);

        // the context features are read back from h_nextn after a host copy injection
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ false,
            /* .nextn_masked     = */ false,
        });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        // Ordinary DFlash can write to the KV cache, but LiliCorr needs to store embeddings across sequences.
        const float * projected = llama_get_embeddings_nextn(params.ctx_dft);
        if (projected) {
            const size_t seq_offset = (size_t) seq_id * lilicorr_rows;
            const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos pos = batch_inject.tokens[i].pos[0];
                if (pos < pos_min) {
                    continue;
                }
                const size_t slot = seq_offset + (size_t) pos % lilicorr_rows;
                std::memcpy(lilicorr_embd.data() + slot * (size_t) n_embd_dec,
                        projected + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                lilicorr_pos[slot] = pos;
            }
        }
    }

public:
    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts, all blocks have the same size
        std::vector<int32_t> i_block_beg(n_seq, -1);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            // the scorer reads a full block
            i_block_beg[seq_id] = batch.size();
            for (int32_t i = 0; i < block_size; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
                // For LiliCorr drafting batch, set state embeddings for use in the associated transformer head.
                const llama_pos pos = dp.pos0 - 1;
                const size_t slot = (size_t) seq_id * lilicorr_rows + (size_t) pos % lilicorr_rows;
                batch.set_embd_state(idx, { lilicorr_embd.data() + slot * (size_t) n_embd_dec, 1, (size_t) n_embd_dec });
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg = i_block_beg[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "LiliCorr scorer produced no lattice");

            int32_t predecessor = 0;
            for (int32_t i = 1; i < params.n_max + 1; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = lilicorr_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f) {
                    // softmax(scores) at the argmax, i.e. 1 / sum(exp(s_k - s_max))
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        sum += std::exp(scores[k] - scores[predecessor]);
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};

#include "../src/chonk/dfly21-driver.h"

static chonk_patterns::proposer common_speculative_pattern_proposer(const llama_context * ctx_tgt) {
    const auto * vocab = llama_model_get_vocab(llama_get_model(ctx_tgt));
    return chonk_patterns::proposer(
            [vocab](llama_token id) { return common_token_to_piece(vocab, id, true); },
            [vocab](const std::string & text) { return common_tokenize(vocab, text, false, false); });
}

static std::string common_speculative_pattern_stats(const chonk_patterns::proposer & p) {
    using namespace chonk_patterns;
    return string_format(", #cycle = %zu (%zu), #numeric = %zu (%zu)",
            p.n_drafts[CYCLE], p.n_tokens[CYCLE], p.n_drafts[NUMERIC], p.n_tokens[NUMERIC]);
}

// Two runs of a request with the same trace verified the same widths, unless a confidence gate cut a draft.
static std::string common_speculative_policy_stats(const chonk::DraftPolicy & p) {
    const auto & widths = p.width_trace();
    size_t sum = 0;
    for (uint8_t w : widths) {
        sum += w;
    }
    std::string s = string_format(", policy = %zu tokens in %zu rounds (MTP p = %.2f, cost %s, trace %08x)",
            sum, widths.size(), p.acceptance(chonk::DraftSource::mtp), p.cost_origin().c_str(), p.trace_hash());
    if (p.footprint_enabled()) {
        const auto fp = p.footprint_stats();
        s += string_format(", fp_ewma = %.3f, fp_rounds = %" PRIu64 ", fp_clamps = %" PRIu64,
                fp.miss_ewma, fp.rounds, fp.clamp_rounds);
    }
    return s;
}

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    common_batch batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    std::vector<bool> token_only;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    // target h rows on the device (llama_set_embeddings_nextn_dev): the catch-up in process() reads row k - 1 of the last
    // target decode in place, and row n_batch_tgt + seq_id for the first token of seq_id, uploaded from pending_h
    // pending_h stays on the host: process() and accept() fetch it before the next target decode overwrites the rows
    bool    dev_rows      = false;
    bool    dev_pending_h = false; // LLAMA_DRAFT_DEV_PENDING_H=1: read step-0 h directly from ctx_tgt h_nextn_dev
    int32_t n_batch_tgt   = 0;
    uint64_t dev_rows_gen = 0;
    std::vector<int32_t>  verify_row0;         // [n_seq] device row of the first verify row, see verify_h_rows
    std::vector<uint64_t> verify_row_gen;      // [n_seq] dev_rows_gen that wrote verify_row0[seq_id]
    std::vector<int32_t>  pending_h_dev_row;   // [n_seq] accepted h row still live in ctx_tgt h_nextn_dev
    std::vector<bool>     pending_h_dev_valid; // [n_seq] true between process()/accept() and next process()/begin()/set_state()
    std::vector<uint64_t> pending_h_dev_gen;   // [n_seq] dev_rows_gen that wrote pending_h_dev_row[seq_id]

    bool dmtp = false;
    bool proxy_head = false;
    chonk_dmtp::cold_policy cold;
    bool cold_enabled = false;
    int32_t adaptive_n       = 0;
    float   adaptive_p_min   = 0.55f;
    int32_t suffix_ext_cap   = 0;
    size_t  n_suffix_ext_hits   = 0;
    size_t  n_suffix_ext_tokens = 0;
    std::vector<chonk_suffix::suffix_ring> tails;
    // CHONK_ADAPTIVE_SUFFIX_W=1, n_seq == 1
    bool wide_on   = false;
    bool wide_open = false; // false: the suffix index of the hybrid opens, MTP only stays tight
    chonk_suffix::wide_gate wide;
    size_t wide_drafted = 0; // tokens of this round that the gate waits for
    chonk_suffix::tail_gate tail_gate; // only for the architectures that opt in
    // CHONK_SUFFIX_PATTERNS=1, the same conditions as wide_on
    bool patterns_on = false;
    chonk_patterns::proposer patterns;
    // CHONK_ADAPTIVE_MTP_DP=1, n_seq == 1
    bool depth_on = false;
    std::vector<float> expected;
    bool    mtp_gate         = false;
    int32_t mtp_min_depth    = 2;
    float   mtp_extend_p     = 0.85f;
    float   mtp_extend_cum_p = 0.70f;
    float   mtp_keep_p       = 0.50f;
    size_t  n_gate_ext_stop  = 0;
    size_t  n_gate_keep_drop = 0;
    std::vector<float> cum_p;

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_out(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd_out(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        token_only.assign(n_seq, false);
        const char * gate_env = std::getenv("LLAMA_SPEC_MTP_GATE");
        char arch[64] = {};
        if (llama_model_meta_val_str(llama_get_model(ctx_dft), "general.architecture", arch, sizeof(arch)) <= 0) {
            arch[0] = '\0';
        }
        auto caps = chonk_dmtp::mtp_tail_arch(arch, std::getenv("CHONK_SUFFIX_EXTEND_MTP"),
                std::getenv("CHONK_MTP_ADAPTIVE_N"), std::getenv("CHONK_SUFFIX_ADAPTIVE_W"));
        caps.single_nextn = n_mtp_layers == 1;
        caps.can_rollback = llama_n_rs_seq(ctx_tgt) > 0;
        caps.single_seq   = n_seq == 1;
        caps.greedy       = !this->params.probabilistic && !params.has_synth();
        dmtp = caps.enabled();
        const bool dmtp_opt_in = dmtp && caps.opt_in; // no cold verify and no device-side pending h until measured
        if (dmtp_opt_in) {
            tail_gate.enabled = chonk_suffix::adaptive_w_enabled();
            SPC_INF("adaptive MTP tail enabled for %s, adaptive width %s\n", arch, tail_gate.enabled ? "on" : "off");
        } else if (caps.arch_allowlisted && caps.opt_in) {
            SPC_INF("adaptive MTP tail not available for %s: needs one MTP layer, one sequence, greedy drafts and target rollback\n", arch);
        }
        proxy_head = dmtp && n_seq == 1 && !params.chonk_tree && llama_chonk_has_proxy(ctx_dft);
        if (dmtp) {
            this->params.n_max = std::min(6, this->params.n_max);
            mtp_extend_p = 0.70f;
            mtp_extend_cum_p = 0.55f;
            mtp_keep_p = 0.45f;
            if (n_seq == 1 && !chonk_cold::routing_config().preset) tails.resize(1);
        }
        if (n_seq == 1 && !this->params.probabilistic && !params.has_synth()) {
            adaptive_n     = chonk_dmtp::adaptive_n_max(std::getenv("CHONK_MTP_ADAPTIVE_N"));
            adaptive_p_min = chonk_dmtp::adaptive_p_min(std::getenv("CHONK_MTP_P_MIN"), 0.55f);
            suffix_ext_cap = chonk_dmtp::suffix_extend_cap(std::getenv("CHONK_SUFFIX_EXTEND_MTP"));
            if (adaptive_n > 0) {
                this->params.n_max = adaptive_n;
            }
            if (suffix_ext_cap > 0) {
                if (tails.empty()) tails.resize(1);
                this->params.mtp_tail_cap = std::min(chonk_dmtp::MAX_SUFFIX_DRAFT,
                        std::max(this->params.mtp_tail_cap, suffix_ext_cap));
            }
        }
        const auto wide_cfg = chonk_suffix::wide_config::from_env();
        const char * opt = std::getenv("LLAMA_DRAFT_GPU_ARGMAX");
        const bool argmax_requested = opt && std::strcmp(opt, "1") == 0;
        cold_enabled = dmtp && !dmtp_opt_in && n_seq == 1 && this->params.cold_verify_cap >= 2 &&
                !params.chonk_tree && !chonk_cold::routing_config().preset && this->params.p_min == 0;
        if (cold_enabled) {
            cold.rho = chonk_dmtp::verify_slope(std::getenv("CHONK_COLD_VERIFY_SLOPE"));
            this->params.n_max = std::min(cold.limit(), this->params.cold_verify_cap);
            this->params.mtp_tail_cap = std::max(this->params.mtp_tail_cap, this->params.cold_verify_cap);
            SPC_INF("cold MTP k=%d rho=%.3f cutoff=%.2f verify_cap=%d\n",
                    this->params.n_max, double(cold.rho), double(cold.cutoff()), this->params.cold_verify_cap + 1);
        }
        if (wide_cfg.on) {
            wide_on = n_seq == 1 && !this->params.probabilistic && !params.has_synth() && !cold_enabled;
            if (wide_on) {
                wide      = chonk_suffix::wide_gate(wide_cfg);
                wide_open = !params.suffix_hybrid;
                tails.resize(1);
                this->params.mtp_tail_cap = std::max(this->params.mtp_tail_cap, std::min({ (int32_t) wide_cfg.max_draft,
                        (int32_t) llama_n_batch(ctx_tgt) - 1, (int32_t) llama_n_ubatch(ctx_tgt) - 1 }));
                SPC_INF("adaptive suffix: up to %zu tokens after a match of %zu, else %zu MTP tokens\n",
                        wide_cfg.max_draft, wide_cfg.min_match, chonk_suffix::wide_config::TIGHT_DRAFT);
            } else {
                SPC_WRN("%s", "CHONK_ADAPTIVE_SUFFIX_W=1 has no effect on MTP, it needs one slot, greedy verification and no cold verify cap\n");
            }
        }
        this->params.pattern_tail_cap = 0;
        if (chonk_patterns::enabled() && !params.suffix_hybrid) { // the suffix index of the hybrid proposes them itself
            patterns_on = n_seq == 1 && !this->params.probabilistic && !params.has_synth() && !cold_enabled;
            if (patterns_on) {
                patterns = common_speculative_pattern_proposer(ctx_tgt);
                this->params.pattern_tail_cap = std::min({ (int32_t) chonk_patterns::MAX_DRAFT,
                        (int32_t) llama_n_batch(ctx_tgt) - 1, (int32_t) llama_n_ubatch(ctx_tgt) - 1 });
                SPC_INF("suffix patterns: cycles and numbers, up to %d tokens\n", this->params.pattern_tail_cap);
            } else {
                SPC_WRN("%s", "CHONK_SUFFIX_PATTERNS=1 has no effect on MTP, it needs one slot, greedy verification and no cold verify cap\n");
            }
        }
        mtp_gate = (cold_enabled || adaptive_n > 0 || (gate_env ? std::strcmp(gate_env, "1") == 0 : dmtp && !argmax_requested)) &&
                !this->params.probabilistic;
        if (adaptive_n > 0 || suffix_ext_cap > 0) {
            SPC_INF("MTP adaptive/suffix enabled: adaptive_n=%d p_min=%.2f suffix_ext_cap=%d\n",
                    adaptive_n, (double) adaptive_p_min, suffix_ext_cap);
        }
        if (mtp_gate) {
            if (const char * v = std::getenv("LLAMA_SPEC_MTP_MIN_DEPTH")) {
                mtp_min_depth = std::max(0, (int) std::strtol(v, nullptr, 10));
            }
            if (const char * v = std::getenv("LLAMA_SPEC_MTP_EXTEND_P")) {
                mtp_extend_p = std::clamp(std::strtof(v, nullptr), 0.0f, 1.0f);
            }
            if (const char * v = std::getenv("LLAMA_SPEC_MTP_EXTEND_CUM_P")) {
                mtp_extend_cum_p = std::clamp(std::strtof(v, nullptr), 0.0f, 1.0f);
            }
            if (const char * v = std::getenv("LLAMA_SPEC_MTP_KEEP_P")) {
                mtp_keep_p = std::clamp(std::strtof(v, nullptr), 0.0f, 1.0f);
            }
            SPC_INF("MTP confidence gate enabled: min_depth=%d extend_p=%.2f extend_cum_p=%.2f keep_p=%.2f\n",
                    mtp_min_depth, (double) mtp_extend_p, (double) mtp_extend_cum_p, (double) mtp_keep_p);
        }
        cum_p.assign(n_seq, 1.0f);
        expected.resize(n_seq);

        if (argmax_requested && this->params.p_min > 0.0f) {
            static std::once_flag warned;
            std::call_once(warned, [&] {
                SPC_WRN("LLAMA_DRAFT_GPU_ARGMAX=1 disabled by p_min=%g. For greedy drafting use --spec-draft-p-min 0\n",
                        double(this->params.p_min));
            });
        }
        const bool use_argmax = !params.chonk_tree && argmax_requested &&
                !this->params.probabilistic && this->params.p_min == 0.0f && !mtp_gate;
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (use_argmax) {
                    if (auto * fast = llama_attach_draft_argmax(ctx_dft, seq_id)) {
                        backend_chains[seq_id] = fast;
                        token_only[seq_id] = true;
                        SPC_INF("MTP backend argmax enabled for seq_id=%d\n", (int) seq_id);
                        continue;
                    }
                    SPC_WRN("MTP backend argmax unavailable for seq_id=%d, trying top-k\n", (int) seq_id);
                }
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt;
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ is_mem_shared);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        this->n_max = std::max({ this->params.n_max, this->params.mtp_tail_cap, this->params.pattern_tail_cap });
        if (chonk_mtp::adaptive_depth_enabled()) {
            depth_on = n_seq == 1 && !cold_enabled && this->params.n_max > 0;
            if (depth_on) {
                SPC_INF("adaptive MTP depth: %d to %d tokens\n", chonk_mtp::depth_min(), this->params.n_max);
            } else {
                SPC_WRN("%s", "CHONK_ADAPTIVE_MTP_DP=1 has no effect, it needs one slot and no cold verify cap\n");
            }
        }
        const auto fp_cfg       = chonk::FootprintConfig::from_env();
        const bool shape_stable = chonk::draft_policy_shape_stable_from_env();
        const bool fp_on        = fp_cfg.enabled && n_seq == 1 && !cold_enabled && this->params.n_max > 0;
        if (fp_on) {
            SPC_INF("footprint-aware speculation: beta_h2d=%.2f, beta_nvme=%.2f, spike=%.2f, release=%.2f, shape_stable=%d\n",
                    double(fp_cfg.beta_h2d), double(fp_cfg.beta_nvme), double(fp_cfg.spike_thresh), double(fp_cfg.release_thresh), int(shape_stable));
        } else if (fp_cfg.enabled) {
            SPC_WRN("%s", "CHONK_SPEC_FOOTPRINT=1 has no effect on MTP, it needs one slot and no cold verify cap\n");
        }
        if (depth_on || wide_on || patterns_on || fp_on) {
            policy.emplace(chonk::DraftPolicy::Limits{ this->params.n_max, this->n_max, (int32_t) llama_n_rs_seq(ctx_tgt),
                    shape_stable, chonk_mtp::depth_min(), this->params.n_min, depth_on || fp_on },
                    chonk::DraftCostTable::from_env(), fp_on ? fp_cfg : chonk::FootprintConfig{});
        }

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        n_batch_tgt = (int32_t) llama_n_batch(ctx_tgt);
        verify_row0.assign(n_seq, -1);
        verify_row_gen.assign(n_seq, 0);
        pending_h_dev_row.assign(n_seq, -1);
        pending_h_dev_valid.assign(n_seq, false);
        pending_h_dev_gen.assign(n_seq, 0);

        // shared memory and chained heads keep the host rows
        if (!is_mem_shared && !chain_heads) {
            dev_rows = llama_set_embeddings_nextn_dev(ctx_tgt, true) && llama_set_ctx_state_src(ctx_dft, ctx_tgt);
            if (!dev_rows) {
                llama_set_ctx_state_src(ctx_dft, nullptr);
                llama_set_embeddings_nextn_dev(ctx_tgt, false);
            }
        }
        const char * dev_ph_env = std::getenv("LLAMA_DRAFT_DEV_PENDING_H");
        dev_pending_h = dev_rows && (dev_ph_env ? std::strcmp(dev_ph_env, "1") == 0 : dmtp && !dmtp_opt_in && n_seq == 1);
        SPC_TRC("- target h rows on the device: %s (step-0 reuse: %s)\n",
                dev_rows ? "yes" : "no", dev_pending_h ? "yes" : "no");
    }

    ~common_speculative_impl_draft_mtp() override {
        auto * ctx_dft = this->params.ctx_dft;
        if (dev_rows) {
            llama_set_ctx_state_src(ctx_dft, nullptr);
            llama_set_embeddings_nextn_dev(this->params.ctx_tgt, false);
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
        if (!tails.empty()) tails.at(seq_id).reset(prompt);
        wide.reset();
        tail_gate.reset();
        patterns.reset();
        if (cold_enabled) {
            cold.acceptance = 1.0f;
            cold.pending = 0;
        }
        if (seq_id >= 0 && seq_id < (llama_seq_id) pending_h_dev_valid.size()) {
            pending_h_dev_valid[seq_id] = false;
            pending_h_dev_row[seq_id]   = -1;
            pending_h_dev_gen[seq_id]   = 0;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / output flag on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() && !batch_in.has_embd()) {
            return true;
        }

        const bool prof_on = chonk_prof_enabled();
        if (prof_on) {
            prof_catchup_rows     = 0;
            prof_catchup_forwards = 0;
            prof_state_h2d_rows   = 0;
            prof_state_d2h_rows   = 0;
            prof_dev_rows         = dev_rows;
        }

        const int32_t n_tokens = batch_in.size();

        // Every target batch overwrites ctx_tgt's h_nextn_dev buffer, so invalidate all prior slot refs first.
        ++dev_rows_gen;
        std::fill(pending_h_dev_valid.begin(), pending_h_dev_valid.end(), false);
        std::fill(pending_h_dev_row.begin(), pending_h_dev_row.end(), -1);
        std::fill(pending_h_dev_gen.begin(), pending_h_dev_gen.end(), 0);

        // remember the first and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (batch_in.tokens[k].seq_id == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared) {
            batch.clear();

            // pair each token with the tgt embedding shifted right by one position, and
            // the first token of each sequence with the pending embedding from a previous run
            // assumes that the tokens in the batch are sequential for each sequence
            // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
            //                                                       ^--- this is a problem
            // TODO:this is generally true, but would be nice to assert it
            if (dev_rows) {
                GGML_ASSERT(n_tokens <= n_batch_tgt && "the target batch exceeds the h_nextn device buffer");
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] >= 0) {
                        llama_set_embeddings_nextn_rows(ctx_tgt, n_batch_tgt + seq_id, 1, pending_h[seq_id].data());
                        if (prof_on) {
                            ++prof_state_h2d_rows;
                        }
                    }
                }
            }

            const float * h_tgt = dev_rows ? nullptr : llama_get_embeddings_nextn(ctx_tgt);

            for (int k = 0; k < n_tokens; ++k) {
                const auto & t = batch_in.tokens[k];

                const llama_seq_id seq_id = t.seq_id;

                // vision tokens carry an embedding instead of an id
                const int32_t idx = t.id != LLAMA_TOKEN_NULL
                    ? batch.add(t.id, t.pos[0], seq_id, false)
                    : batch.add_embd(t.embd, t.pos.data(), seq_id, false);

                if (dev_rows) {
                    batch.set_embd_state_row(idx, k == i_batch_beg[seq_id] ? n_batch_tgt + seq_id : k - 1);
                    continue;
                }

                const float * h_row = k == i_batch_beg[seq_id]
                    ? pending_h[seq_id].data()
                    : h_tgt + (size_t) (k - 1) * n_embd;

                batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
            }

            auto * mem_dft = llama_get_memory(ctx_dft);

            bool ok = true;
            for (int head = 0; head < n_mtp_layers; ++head) {
                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] < 0) {
                            continue;
                        }
                        llama_memory_seq_rm(mem_dft, seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0], -1);
                    }
                    llama_set_nextn_layer_offset(ctx_dft, head);
                }

                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (prof_on) {
                    ++prof_catchup_forwards;
                    prof_catchup_rows += n_tokens;
                }
                if (rc != 0) {
                    SPC_ERR("llama_process(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                            head, (int) rc, (int) batch_in.tokens[0].pos[0]);
                    ok = false;
                    break;
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }
            if (!ok) {
                return false;
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            if (is_mem_shared && !batch_in.tokens[i_batch_end[seq_id]].output) {
                verify_h_rows[seq_id] = 0;
                continue;
            }

            const bool all_rows_output = std::all_of(
                    batch_in.tokens.begin() + i_batch_beg[seq_id],
                    batch_in.tokens.begin() + i_batch_end[seq_id] + 1,
                    [](const common_batch::token & token) { return token.output; });
            const int32_t h_rows = is_mem_shared && !all_rows_output ? 1 : n_rows;
            const int32_t h_offset = is_mem_shared && !all_rows_output ? i_batch_end[seq_id] : i_batch_beg[seq_id];

            verify_h_rows[seq_id] = h_rows;

            if (dev_rows) {
                // the rows stay on the device until the next target decode, only the pending row comes to the host
                verify_row0[seq_id]         = h_offset;
                verify_row_gen[seq_id]      = dev_rows_gen;
                pending_h_dev_row[seq_id]   = h_offset + h_rows - 1;
                pending_h_dev_valid[seq_id] = true;
                pending_h_dev_gen[seq_id]   = dev_rows_gen;
                llama_get_embeddings_nextn_rows(ctx_tgt, h_offset + h_rows - 1, 1, pending_h[seq_id].data());
                if (prof_on) {
                    ++prof_state_d2h_rows;
                }
                continue;
            }

            verify_h[seq_id].resize((size_t) h_rows * n_embd);

            for (int32_t i = 0; i < h_rows; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, h_offset + i);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
                if (prof_on) {
                    ++prof_state_d2h_rows;
                }
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (h_rows - 1) * n_embd, row_bytes);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;
        const bool prof_on = chonk_prof_enabled();

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        int tail_cap = 0;
        if (cold_enabled) {
            fixed_verify = false;
            cold.pending = 0;
        }
        const size_t suffix_hard_cap = suffix_ext_cap > 0 ? (size_t) suffix_ext_cap : 7u;
        const int32_t suffix_max = std::max(params.n_max, params.mtp_tail_cap);
        round = {};
        wide_drafted = 0;
        bool tight = false;

        const auto allowed = [&](chonk::DraftSource source) {
            const auto & dp = dparams[0];
            return dp.drafting && dp.prompt && chonk::draft_source_allowed(source,
                    !dp.result_q && dp.tree_margin < 0 && params.p_min == 0, dp.grammar);
        };
        // The exact match, the pattern and the MTP head bid, once per round. True if the round copies tokens: a pattern is
        // drafted here, an exact match by the caller.
        const auto decide = [&](size_t exact, size_t match) {
            auto & dp = dparams[0];
            if (!policy || params.n_max <= 0 || !dp.drafting) {
                return false;
            }
            const int32_t neural = depth_on || (policy && policy->footprint_enabled()) || !tight ? params.n_max :
                    std::min(params.n_max, std::max((int32_t) chonk_suffix::wide_config::TIGHT_DRAFT, params.n_min));
            chonk_patterns::proposal p;
            if (patterns_on && allowed(chonk::DraftSource::pattern)) {
                const int32_t cap = chonk_dmtp::resolve_tail_cap((int32_t) n_seq, params.pattern_tail_cap, dp.n_max,
                        (int32_t) llama_n_rs_seq(params.ctx_tgt),
                        (int32_t) llama_moe_cache_graph_limit(params.ctx_tgt), (int32_t) chonk_patterns::MAX_DRAFT);
                p = patterns.propose(*dp.prompt, dp.id_last, (size_t) cap,
                        std::max(chonk_suffix::wide_config::TIGHT_DRAFT, (size_t) std::max(params.n_min - 1, 0)));
            }
            const chonk::DraftOffer offers[] = {
                { chonk::DraftSource::mtp,     neural,                 0,                 1.0f },
                { chonk::DraftSource::suffix,  (int32_t) exact,        (int32_t) match,   1.0f },
                { chonk::DraftSource::pattern, (int32_t) p.ids.size(), (int32_t) p.match, 1.0f },
            };
            round = policy->next(offers, 3, dp.n_max > 0 ? dp.n_max : INT32_MAX);
            if (round.source == chonk::DraftSource::pattern) {
                p.ids.resize(round.width);
                *dp.result = p.ids;
                patterns.drafted(p);
                tail_gate.cancel();
            }
            return round.source > chonk::DraftSource::mtp;
        };

        if (wide_on && params.n_max > 0) {
            auto & dp = dparams[0];
            chonk_suffix::suffix_ring::found hit;
            size_t len = 0;
            if (allowed(chonk::DraftSource::suffix)) {
                tight = true;
                if (wide_open) {
                    const int32_t cap = chonk_dmtp::resolve_tail_cap((int32_t) n_seq, suffix_max, dp.n_max,
                            (int32_t) llama_n_rs_seq(params.ctx_tgt),
                            (int32_t) llama_moe_cache_graph_limit(params.ctx_tgt), (int32_t) wide.config().max_draft);
                    tails[0].sync(*dp.prompt);
                    hit = tails[0].find(*dp.prompt, dp.id_last);
                    len = wide.plan(hit.match, std::min(hit.avail, (size_t) std::max(cap, 0)));
                    if (len <= chonk_suffix::wide_config::TIGHT_DRAFT || len < (size_t) std::max(params.n_min, 0)) len = 0;
                }
            }
            if (decide(len, hit.match)) {
                if (round.source == chonk::DraftSource::suffix) {
                    dp.result->assign(dp.prompt->begin() + hit.at, dp.prompt->begin() + hit.at + round.width);
                    wide.drafted(wide_drafted = round.width);
                }
                return;
            }
        } else if (!tails.empty() && params.n_max > 0) {
            auto & dp = dparams[0];
            size_t order = 0;
            if (cold_enabled && dp.drafting) dp.result_q = nullptr; // greedy MTP supplies no rejection distribution
            if (allowed(chonk::DraftSource::suffix)) {
                const int32_t base_cap = cold_enabled ? params.cold_verify_cap :
                        suffix_ext_cap > 0 ? std::min(suffix_max, suffix_ext_cap) : suffix_max;
                tail_cap = chonk_dmtp::resolve_tail_cap((int32_t) n_seq, base_cap, dp.n_max,
                        (int32_t) llama_n_rs_seq(params.ctx_tgt),
                        (int32_t) llama_moe_cache_graph_limit(params.ctx_tgt));
                tails[0].sync(*dp.prompt);
                tail_gate.observe(*dp.prompt);
                if (tail_cap >= params.n_min && tail_cap > 0) {
                    order = tails[0].propose_after(*dp.prompt, dp.id_last, *dp.result, (size_t) tail_cap, true,
                            (size_t) params.n_min, suffix_hard_cap, cold_enabled);
                }
            }
            const bool copied = decide(order ? dp.result->size() : 0, order);
            if (round.source == chonk::DraftSource::pattern) return;
            if (policy && order) dp.result->resize(copied ? round.width : 0);
            if (policy ? copied : order > 0) {
                // the strong probe matches 8 tokens, which the gate never shortens
                tail_gate.trim(*dp.prompt, dp.id_last, order, 0, *dp.result);
                return;
            }
            if (cold_enabled && allowed(chonk::DraftSource::suffix)) {
                if (!llama_n_rs_seq(params.ctx_tgt)) return;
                tail_cap = chonk_dmtp::cold_bucket(tail_cap);
                if (!tail_cap || tail_cap < params.n_min) return;
                fixed_verify = true;
            }
        } else if (decide(0, 0)) {
            return;
        }

        const int neural_cap = fixed_verify ? chonk_dmtp::cold_bucket(std::min(params.n_max, tail_cap)) :
                policy && dparams[0].drafting ? round.width : params.n_max;
        // build_inp_embd_state checks embd_state_row for the whole ubatch, so all drafting seqs must agree
        bool all_dev_pending = dev_pending_h && !chain_heads;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }
            const int32_t seq_cap = (dp.n_max > 0) ? std::min(neural_cap, dp.n_max) : neural_cap;
            if (seq_cap <= 0) {
                continue;
            }
            if (!pending_h_dev_valid[seq_id] || pending_h_dev_row[seq_id] < 0 || pending_h_dev_gen[seq_id] != dev_rows_gen) {
                all_dev_pending = false;
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            const int32_t seq_cap = (dp.n_max > 0) ? std::min(neural_cap, dp.n_max) : neural_cap;
            if (seq_cap <= 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            cum_p[seq_id]    = 1.0f;
            expected[seq_id] = 1.0f;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
            if (all_dev_pending) {
                batch.set_embd_state_row(idx, pending_h_dev_row[seq_id]);
            } else {
                batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });
            }

            i_last[seq_id] = idx;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        if (n_drafting == 0) {
            return;
        }

        // Rebuild from the accepted prompt each round so rollback and slot reuse cannot leak IDs.
        llama_chonk_proposal proposal;
        const bool use_proxy = proxy_head && !dparams[0].result_q && dparams[0].tree_margin < 0;
        if (use_proxy) {
            chonk_dmtp::seed_recent(proposal.recent, dparams[0].prompt, dparams[0].id_last);
        }

        int i = 0;

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < pos0
            // (prompt + accepted prefix) - nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is pos0, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            int ret = use_proxy ? llama_chonk_draft_step(ctx_dft, batch.get(), proposal)
                                : llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (prof_on) {
                ++prof_draft_forwards;
            }
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;
                const int32_t seq_cap = (dp.n_max > 0) ? std::min(neural_cap, dp.n_max) : neural_cap;

                llama_token id;
                float p_top1 = 1.0f;
                const llama_token_data_array * cur_p = nullptr;
                const bool compact = use_proxy && proposal.result[0] >= 0;
                if (compact) {
                    id = llama_token(proposal.result[0]);
                    p_top1 = proposal.result[1];
                    if (!(p_top1 >= (fixed_verify ? cold.cutoff() : std::max(0.20f, params.p_min)))) {
                        ++n_gate_keep_drop;
                        drafting[seq_id] = false;
                        --n_drafting;
                        continue;
                    }
                    chonk_dmtp::remember(proposal.recent, id);
                } else if (token_only[seq_id]) {
                    // common_sampler_sample would first materialize the absent candidate array.
                    const llama_token row = llama_get_sampled_token_ith(ctx_dft, i_last[seq_id]);
                    id = llama_draft_to_target(llama_get_model(ctx_dft), row);
                } else {
                    const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);

                    cur_p = common_sampler_get_candidates(smpl, true);
                    p_top1 = cur_p->size > 0 ? cur_p->data[0].p : 0.0f;

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    // add drafted token for each sequence
                    id = dp.result_q ? id_sampled : cur_p->data[0].id;

                    // only collect very high-confidence draft tokens
                    if (p_top1 < params.p_min) {
                        drafting[seq_id] = false;
                        n_drafting--;

                        continue;
                    }

                    // Stage 2 (keep gate): drop uncertain optional extension tokens before target verify
                    const float keep_p = adaptive_n > 0 ? std::min(mtp_keep_p, adaptive_p_min) : mtp_keep_p;
                    const bool keep = fixed_verify ? p_top1 >= cold.cutoff() :
                            (dmtp || adaptive_n > 0) ? chonk_dmtp::keep((int) result.size(), mtp_min_depth, p_top1, keep_p) :
                            (int32_t) result.size() < mtp_min_depth || !(p_top1 < mtp_keep_p);
                    if (mtp_gate && !keep) {
                        n_gate_keep_drop++;
                        drafting[seq_id] = false;
                        n_drafting--;

                        continue;
                    }
                }

                common_sampler_accept(smpl, id, true);

                if (i == 0 && dp.tree_margin >= 0 && !dp.result_q && !params.probabilistic &&
                        cur_p && cur_p->size >= 2 && id == cur_p->data[0].id &&
                        chonk_tree::width(dp.tree_margin, id, cur_p->data[1].id,
                            cur_p->data[0].logit, cur_p->data[1].logit) == 4) {
                    dp.sibling = cur_p->data[1].id;
                }
                result.push_back(id);
                cum_p[seq_id] *= p_top1;
                expected[seq_id] += cum_p[seq_id];

                // U3 SP-MoE: submit up to 4 predicted pairs per MTP append for the verify window.
                if (llama_chonk_spmoe_enabled() && n_seq == 1) {
                    const llama_token prev_tok = result.size() >= 2 ? result[result.size() - 2] : dp.id_last;
                    llama_chonk_spmoe_draft_hint(params.ctx_tgt, seq_id, (int32_t) result.size(), prev_tok, id);
                }

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                // Stop inside the MTP loop at the chosen neural/request cap (avoid wasted forwards & final h_row fetch)
                if (seq_cap <= (int32_t) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                // Stage 1 (extend gate): stop chaining further draft forwards when confidence drops
                const int depth = (int) result.size();
                if (fixed_verify) {
                    if (!cold.extend(depth, seq_cap, p_top1, cum_p[seq_id], expected[seq_id])) {
                        ++n_gate_ext_stop;
                        drafting[seq_id] = false;
                        --n_drafting;
                        continue;
                    }
                } else if (adaptive_n > 0 && !token_only[seq_id]) {
                    if (!chonk_dmtp::should_chain(depth, seq_cap, p_top1, cum_p[seq_id], adaptive_p_min)) {
                        n_gate_ext_stop++;
                        drafting[seq_id] = false;
                        n_drafting--;
                        continue;
                    }
                } else if (!compact && mtp_gate && !token_only[seq_id] &&
                        ((depth >= mtp_min_depth && (p_top1 < mtp_extend_p || cum_p[seq_id] < mtp_extend_cum_p)) ||
                         (dmtp && chonk_dmtp::best_k(depth, seq_cap, p_top1, cum_p[seq_id], expected[seq_id]) == depth))) {
                    n_gate_ext_stop++;
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);
                if (prof_on) {
                    ++prof_state_d2h_rows;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        const int32_t idx = batch.add(tok, dp.pos0 + t, seq_id, t == n_rows - 1);
                        batch.set_embd_state(idx, { chain_h[seq_id].data() + (size_t) t * n_embd, 1, (size_t) n_embd });
                        i_last[seq_id] = idx;
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    const int32_t idx = batch.add(id, dp.pos0, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                } else {
                    const int32_t idx = batch.add(id, dp.pos0 + i + 1, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                }
            }

            if (batch.size() == 0) {
                break;
            }

            ++i;
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            round.width = std::min(round.width, (int32_t) dp.result->size());
            if (tail_cap > 0 && !dp.result->empty()) {
                const size_t before = dp.result->size();
                const size_t order = tails[0].propose_after(*dp.prompt, dp.id_last, *dp.result, (size_t) tail_cap, false, 1, suffix_hard_cap);
                tail_gate.trim(*dp.prompt, dp.id_last, order, before, *dp.result);
                if (fixed_verify) {
                    dp.result->resize(chonk_dmtp::cold_bucket((int) dp.result->size()));
                    cold.pending = (int) std::min(before, dp.result->size());
                }
                if (dp.result->size() > before) {
                    n_suffix_ext_hits++;
                    n_suffix_ext_tokens += dp.result->size() - before;
                }
            }
            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
                tail_gate.cancel();
            }
            if (tight) {
                // a longer MTP draft is still not a wide one
                wide_drafted = depth_on ? std::min(dp.result->size(), chonk_suffix::wide_config::TIGHT_DRAFT) : dp.result->size();
                wide.drafted(wide_drafted);
            }
            round.width = std::min(round.width, (int32_t) dp.result->size());
        }
    }

    void on_draft_truncated(llama_seq_id seq_id, size_t n_draft) override {
        common_speculative_impl::on_draft_truncated(seq_id, n_draft);
        if (round.source == chonk::DraftSource::pattern) {
            patterns.truncated(n_draft);
        } else if (n_draft < wide_drafted) {
            wide.drafted(wide_drafted = n_draft);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        if (!is_other) learn();
        if (!is_other && patterns_on) patterns.observe(n_learn);
        if (!is_other && wide_on) wide.observe(n_learn);
        if (!is_other && cold.pending) cold.observe(n_accepted);
        if (is_other) tail_gate.cancel();
        else tail_gate.accept(n_accepted);
        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        if (dev_rows && verify_row_gen[seq_id] == dev_rows_gen) {
            pending_h_dev_row[seq_id]   = verify_row0[seq_id] + i_h;
            pending_h_dev_valid[seq_id] = true;
            pending_h_dev_gen[seq_id]   = dev_rows_gen;
            // process() already fetched the last row
            if (i_h != n_rows - 1) {
                llama_get_embeddings_nextn_rows(params.ctx_tgt, verify_row0[seq_id] + i_h, 1, pending_h[seq_id].data());
                if (chonk_prof_enabled()) {
                    ++prof_state_d2h_rows;
                }
            }
            return;
        }
        if (dev_rows) {
            pending_h_dev_valid[seq_id] = false;
            pending_h_dev_row[seq_id]   = -1;
            pending_h_dev_gen[seq_id]   = 0;
            return;
        }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        data.resize(row_bytes);
        std::memcpy(data.data(), pending_h[seq_id].data(), row_bytes);
        if (chonk_prof_enabled()) {
            const_cast<common_speculative_impl_draft_mtp *>(this)->prof_state_get_calls++;
        }
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        if (data.size() != row_bytes) {
            return;
        }
        if (chonk_prof_enabled()) {
            ++prof_state_set_calls;
        }
        std::memcpy(pending_h[seq_id].data(), data.data(), row_bytes);
        pending_h_dev_valid[seq_id] = false;
        pending_h_dev_row[seq_id]   = -1;
        pending_h_dev_gen[seq_id]   = 0;
    }

    std::string extra_stats() const override {
        std::string s;
        if (mtp_gate) {
            s += string_format(", #gate_ext_stop = %zu, #gate_keep_drop = %zu",
                    n_gate_ext_stop, n_gate_keep_drop);
        }
        if (n_suffix_ext_hits > 0) {
            s += string_format(", #suffix_ext = %zu (+%zu)", n_suffix_ext_hits, n_suffix_ext_tokens);
        }
        if (patterns_on) {
            s += common_speculative_pattern_stats(patterns);
        }
        if (policy) {
            s += common_speculative_policy_stats(*policy);
        }
        return s;
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;
    std::vector<chonk_suffix::index> suffix;
    llama_context * target = nullptr;
    bool patterns_on = false; // CHONK_SUFFIX_PATTERNS=1 with the suffix hybrid and one slot
    chonk_patterns::proposer patterns;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
        , suffix(params.suffix_hybrid ? n_seq : 0)
        , target(params.draft.ctx_tgt)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
        patterns_on = chonk_patterns::enabled() && suffix.size() == 1 && target;
        if (patterns_on) {
            patterns = common_speculative_pattern_proposer(target);
        } else if (chonk_patterns::enabled() && !suffix.empty()) {
            SPC_WRN("%s", "CHONK_SUFFIX_PATTERNS=1 has no effect, it needs one slot\n");
        }
        const auto fp_cfg       = chonk::FootprintConfig::from_env();
        const bool shape_stable = chonk::draft_policy_shape_stable_from_env();
        const bool fp_on        = fp_cfg.enabled && suffix.size() == 1 && target != nullptr;
        if (suffix.size() == 1 && target && (patterns_on || chonk_suffix::wide_config::from_env().on || fp_on)) {
            // Without footprint control the longest match is best; with CHONK_SPEC_FOOTPRINT=1 adapt width to cache pressure.
            policy.emplace(chonk::DraftPolicy::Limits{ 0, this->n_max, (int32_t) llama_n_rs_seq(target),
                    shape_stable, 0, 0, fp_on },
                    chonk::DraftCostTable::from_env(), fp_on ? fp_cfg : chonk::FootprintConfig{});
        }
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        patterns.reset();
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (suffix.empty()) {
                *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
                continue;
            }
            auto & idx = suffix[seq_id];
            idx.sync(*dp.prompt, dp.id_last);
            int cap = std::min<int>(params.size_m, dp.n_max);
            if (auto rs = llama_n_rs_seq(target)) cap = std::min(cap, (int) rs);
            if (auto g = llama_moe_cache_graph_limit(target)) cap = std::min(cap, (int) g - 1);
            if (cap >= 4) idx.propose(*dp.result, (size_t) cap);
            if (!policy) {
                continue;
            }
            chonk_patterns::proposal p;
            if (cap >= 4 && patterns_on && chonk::draft_source_allowed(chonk::DraftSource::pattern,
                    !dp.result_q && dp.tree_margin < 0, dp.grammar)) {
                p = patterns.propose(*dp.prompt, dp.id_last, (size_t) cap, 3);
            }
            const chonk::DraftOffer offers[] = {
                { chonk::DraftSource::suffix,  (int32_t) dp.result->size(), 0,                 1.0f },
                { chonk::DraftSource::pattern, (int32_t) p.ids.size(),      (int32_t) p.match, 1.0f },
            };
            round = policy->next(offers, 2, cap);
            if (round.source == chonk::DraftSource::pattern) {
                idx.cancel();
                p.ids.resize(round.width);
                *dp.result = p.ids;
                patterns.drafted(p);
            } else if (round.source == chonk::DraftSource::suffix) {
                if ((size_t) round.width < dp.result->size()) {
                    dp.result->resize(round.width);
                }
            } else if (round.source == chonk::DraftSource::none) {
                idx.cancel();
                dp.result->clear();
            }
        }
    }

    void on_draft_truncated(llama_seq_id seq_id, size_t n_draft) override {
        common_speculative_impl::on_draft_truncated(seq_id, n_draft);
        if (round.source == chonk::DraftSource::pattern) patterns.truncated(n_draft);
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool is_other) override {
        if (is_other) return;
        learn();
        if (patterns_on) patterns.observe(n_learn);
    }

    std::string extra_stats() const override {
        return (patterns_on ? common_speculative_pattern_stats(patterns) : std::string()) +
               (policy ? common_speculative_policy_stats(*policy) : std::string());
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    // opt-in exact source-span confirmation + per-slot session isolation (LLAMA_SPEC_NGRAM_EXACT=1)
    bool   exact_mode     = false;
    bool   session_scope  = false; // false = request-scoped (wiped on begin), true = per-slot prior-request reuse
    bool   allow_partial  = true;
    bool   unique_only    = false;
    size_t min_partial    = 2;
    size_t exact_max_hist = 65536;

    // diagnostics
    size_t n_prompt_hits    = 0;
    size_t n_output_hits    = 0;
    size_t n_prior_hits     = 0;
    size_t n_partial_hits   = 0;
    size_t n_collisions     = 0;
    size_t n_miss_fallbacks = 0;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // source tag of the last exact draft (0=none, 1=prompt, 2=output, 3=prior_session)
        int last_source = common_ngram_exact_index::SOURCE_NONE;

        // consecutive accept rounds with low acceptance fraction (< 0.25)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;
    std::vector<common_ngram_exact_index> cur_idx;
    std::vector<common_ngram_exact_index> prior_idx;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.ngram_mod.n_max)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        const char * exact_env = std::getenv("LLAMA_SPEC_NGRAM_EXACT");
        exact_mode = exact_env && std::strcmp(exact_env, "1") == 0;
        if (exact_mode) {
            if (const char * scope_env = std::getenv("LLAMA_SPEC_NGRAM_SCOPE")) {
                session_scope = std::strcmp(scope_env, "session") == 0;
            }
            if (const char * part_env = std::getenv("LLAMA_SPEC_NGRAM_ALLOW_PARTIAL")) {
                allow_partial = std::strcmp(part_env, "0") != 0;
            }
            if (const char * uniq_env = std::getenv("LLAMA_SPEC_NGRAM_UNIQUE_ONLY")) {
                unique_only = std::strcmp(uniq_env, "1") == 0;
            }
            if (const char * mp_env = std::getenv("LLAMA_SPEC_NGRAM_MIN_PARTIAL")) {
                min_partial = std::max<size_t>(1, (size_t) std::strtoul(mp_env, nullptr, 10));
            }
            if (const char * mh_env = std::getenv("LLAMA_SPEC_NGRAM_MAX_HISTORY")) {
                exact_max_hist = std::clamp<size_t>((size_t) std::strtoul(mh_env, nullptr, 10), 1024, 262144);
            }
            cur_idx.reserve(n_seq);
            if (session_scope) {
                prior_idx.reserve(n_seq);
            }
            for (uint32_t s = 0; s < n_seq; ++s) {
                cur_idx.emplace_back((uint16_t) this->params.n_match, exact_max_hist);
                if (session_scope) {
                    prior_idx.emplace_back((uint16_t) this->params.n_match, exact_max_hist);
                }
            }
            SPC_INF("ngram_mod exact mode enabled: scope=%s allow_partial=%d min_partial=%zu unique_only=%d max_hist=%zu host_bytes=%.2f MiB\n",
                    session_scope ? "session" : "request", (int) allow_partial, min_partial, (int) unique_only,
                    exact_max_hist,
                    (double) (n_seq * (session_scope ? 2 : 1) * cur_idx.front().size_bytes()) / (1024.0 * 1024.0));
        }

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) sinfos.size()) {
            return;
        }
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;
        sinfo.last_source = common_ngram_exact_index::SOURCE_NONE;
        sinfo.n_low = 0;

        if (exact_mode) {
            if (session_scope && !cur_idx[seq_id].empty()) {
                prior_idx[seq_id].swap(cur_idx[seq_id]);
            }
            cur_idx[seq_id].reset(prompt.size());
            cur_idx[seq_id].sync(prompt.data(), prompt.size(), prompt.size());
            sinfo.i_last = prompt.size();
            return;
        }

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
            if (chonk_prof_enabled()) {
                prof_ngram_reset = true;
            }
            sinfo.i_last = 0;
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;
        sinfo.last_source = common_ngram_exact_index::SOURCE_NONE;

        const int32_t cap = (dparams.n_max > 0) ? std::min(params.n_max, dparams.n_max) : params.n_max;
        if (cap <= 0) {
            return;
        }

        const size_t cur_len = prompt.size();
        if (exact_mode) {
            auto & cidx = cur_idx[seq_id];
            cidx.sync(prompt.data(), cur_len, cidx.get_prompt_len());
            sinfo.i_last = cur_len;

            result.resize(cap);
            auto mr = cidx.draft(
                    prompt.data(), cur_len, dparams.id_last,
                    result.data(), (size_t) cap, (size_t) std::max(0, params.n_min),
                    allow_partial, min_partial, unique_only,
                    common_ngram_exact_index::SOURCE_NONE);
            n_collisions += mr.n_collisions;

            if (session_scope && !prior_idx[seq_id].empty()) {
                std::vector<llama_token> prior_buf(cap);
                auto pmr = prior_idx[seq_id].draft(
                        prompt.data(), cur_len, dparams.id_last,
                        prior_buf.data(), (size_t) cap, (size_t) std::max(0, params.n_min),
                        allow_partial, min_partial, unique_only,
                        common_ngram_exact_index::SOURCE_PRIOR_SESSION);
                n_collisions += pmr.n_collisions;

                // Pick the longer exact suffix match across cur_idx vs prior_idx.
                // On ties, prefer prior_idx over stale SOURCE_PROMPT (crucial for multi-turn code refactors!).
                const bool prior_wins = pmr.len > 0 && (
                        mr.len == 0 ||
                        pmr.match_len > mr.match_len ||
                        (pmr.match_len == mr.match_len &&
                         mr.source == common_ngram_exact_index::SOURCE_PROMPT &&
                         pmr.len >= mr.len));
                if (prior_wins) {
                    result.swap(prior_buf);
                    mr = pmr;
                }
            }

            if (mr.len == 0) {
                result.clear();
                n_miss_fallbacks++;
                return;
            }

            result.resize(mr.len);
            sinfo.n_draft_last = mr.len;
            sinfo.last_source  = mr.source;
            if (mr.partial) {
                n_partial_hits++;
            }
            if (mr.source == common_ngram_exact_index::SOURCE_PROMPT) {
                n_prompt_hits++;
            } else if (mr.source == common_ngram_exact_index::SOURCE_OUTPUT) {
                n_output_hits++;
            } else if (mr.source == common_ngram_exact_index::SOURCE_PRIOR_SESSION) {
                n_prior_hits++;
            }
            return;
        }

        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + cap);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < cap; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void on_draft_truncated(llama_seq_id seq_id, size_t n_draft) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) sinfos.size()) {
            sinfos[seq_id].n_draft_last = n_draft;
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= (exact_mode ? 16 : 5)) {
                    if (exact_mode) {
                        // per-slot isolation: only clear this slot's stale prior-session ring, never global state
                        if (session_scope && sinfo.last_source == common_ngram_exact_index::SOURCE_PRIOR_SESSION) {
                            if (verbose) {
                                SPC_TRC("low acceptance streak (%d) - resetting prior_idx for seq_id=%d\n", sinfo.n_low, (int) seq_id);
                            }
                            prior_idx[seq_id].reset(0);
                            if (chonk_prof_enabled()) {
                                prof_ngram_reset = true;
                            }
                        }
                        sinfo.n_low = 0;
                    } else {
                        if (verbose) {
                            SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                        }

                        mod.reset();
                        if (chonk_prof_enabled()) {
                            prof_ngram_reset = true;
                        }
                        sinfo.n_low = 0;
                        sinfo.i_last = 0;
                    }
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }

    std::string extra_stats() const override {
        if (!exact_mode) {
            return "";
        }
        return string_format(", #src(p,o,s) = (%zu, %zu, %zu), #partial = %zu, #coll = %zu, #miss = %zu",
                n_prompt_hits, n_output_hits, n_prior_hits, n_partial_hits, n_collisions, n_miss_fallbacks);
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
    {
        const auto & ngram = params.ngram_cache;

        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                ngram.lookup_cache_static.empty() ? "none" : ngram.lookup_cache_static.c_str(),
                ngram.lookup_cache_dynamic.empty() ? "none" : ngram.lookup_cache_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!ngram.lookup_cache_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(ngram.lookup_cache_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (const std::ifstream::failure &) {
                SPC_ERR("failed to open static lookup cache: %s\n", ngram.lookup_cache_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!ngram.lookup_cache_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(ngram.lookup_cache_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (const std::ifstream::failure &) {
                std::error_code ec;
                const bool exists = std::filesystem::exists(ngram.lookup_cache_dynamic, ec);
                if (!exists && !ec) {
                    // missing file is created on destruction
                    SPC_WRN("dynamic lookup cache file does not exist: %s, starting with empty cache\n",
                            ngram.lookup_cache_dynamic.c_str());
                } else {
                    SPC_ERR("failed to open dynamic lookup cache: %s\n", ngram.lookup_cache_dynamic.c_str());
                    GGML_ABORT("Couldn't read dynamic lookup cache");
                }
            }
        }
    }

    ~common_speculative_impl_ngram_cache() override {
        if (params.lookup_cache_dynamic.empty() || sinfos.empty()) {
            return;
        }

        auto & dynamic_cache = sinfos.front().ngram_cache_dynamic;
        for (auto & sinfo : sinfos) {
            common_ngram_cache_merge(dynamic_cache, sinfo.ngram_cache_context);
        }

        SPC_INF("saving dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
        common_ngram_cache_save(dynamic_cache, params.lookup_cache_dynamic);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        sinfos[seq_id].cache_size = 0;
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        if (sinfo.cache_size < inp.size()) {
            // Update context ngram cache with the full history so n-grams
            // ending at the new tokens have their preceding context
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    inp, inp.size() - sinfo.cache_size, false);
            sinfo.cache_size = inp.size();
        }

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;

    // optional target context handle for runtime verify-width capping (n_rs_seq + 1, moe_cache graph limit)
    const llama_context * ctx_tgt = nullptr;

    // opt-in LLAMA_CHONK_PROFILE=1 per-seq round records (empty when disabled)
    std::vector<common_speculative_round_profile> prof_rounds;
    common_speculative_impl_ngram_simple * suffix = nullptr;
    common_speculative_impl_draft_mtp * mtp = nullptr;
    llama_context * lazy = nullptr;
    bool hit = false;
    chonk_suffix::journal deferred;

    // one sequence: rows that the target verified since the last draft, and the tokens of that draft
    int32_t round_rows = 0;
    int32_t round_drafted = 0;

    // Wave A2: previous cumulative MoE cache counters for per-round delta footprint tracking
    llama_chonk_moe_counters moe_prev;
    bool moe_prev_valid = false;

    // the verify width cap disabled an n-gram drafter / any drafter, each is reported once
    bool warned_ngram_cap = false;
    bool warned_width_cap = false;

    // opt-in CHONK_SUFFIX_COPY_LOCK=1 per-seq suffix matcher + copy-lock draft-skip state
    std::vector<chonk::SuffixAnchor> suffix_anchors;
    std::vector<bool>                copy_lock_active;
    std::vector<uint8_t>             copy_lock_hit_buf;

    // Only single-sequence, text, partially trimmable draft contexts get here.
    bool capture(const common_batch & input) {
        const std::vector<float> empty;
        const size_t first = deferred.ids.size()+1;
        for (int i = 0; i < input.size(); ++i) {
            const auto & t = input.tokens[i];
            if (t.seq_id != 0 || t.id == LLAMA_TOKEN_NULL || t.embd.data) return false;
            float * dst = deferred.push(t.pos[0], t.id, mtp ? mtp->pending_h[0] : empty);
            if (mtp) {
                mtp->pending_h_dev_valid[0] = false;
                if (!mtp->dev_rows) {
                    const float * row = llama_get_embeddings_nextn_ith(mtp->params.ctx_tgt, i);
                    if (!row) return false;
                    std::copy_n(row, deferred.width, dst);
                }
            }
        }
        if (mtp && mtp->dev_rows && input.size() &&
                !llama_get_embeddings_nextn_rows(mtp->params.ctx_tgt, 0, input.size(),
                    deferred.h.data()+first*deferred.width)) return false;
        if (mtp && !prof_rounds.empty()) prof_rounds[0].n_state_d2h_rows += input.size();
        return true;
    }

    void catch_up() {
        auto & j = deferred;
        if (j.ids.empty()) return;
        common_batch rows(lazy);
        for (size_t i = 0; i < j.ids.size();) {
            rows.clear();
            const size_t end = std::min(j.ids.size(), i + llama_n_batch(lazy));
            for (; i < end; ++i) {
                int r = rows.add(j.ids[i], j.start + (llama_pos) i, 0, !mtp && i+1 == end);
                if (mtp) GGML_ASSERT(rows.set_embd_state(r, {j.h.data()+i*j.width, 1, j.width}));
            }
            if (llama_process(lazy, LLAMA_PROCESS_TYPE_DECODE, rows.get()) != 0)
                throw std::runtime_error("suffix draft KV catch-up failed");
            if (!prof_rounds.empty()) ++prof_rounds[0].n_draft_forwards;
        }
        if (mtp) std::copy_n(j.h.data()+j.ids.size()*j.width, j.width, mtp->pending_h[0].data());
        j = {};
    }
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static std::unique_ptr<common_speculative_impl_ngram_cache> create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq) {
    uint16_t n_draft = 8; // TODO get from config?

    return std::make_unique<common_speculative_impl_ngram_cache>(config.params, n_seq, n_draft);
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:           return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:   return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:   return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:      return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:   return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:   return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:  return "draft-dflash2";
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: return "draft-lilicorr";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLY21:   return "draft-dfly21";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:   return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:    return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:  return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:      return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:    return "ngram-cache";
        default:                                     return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch == "hy_v4_flash_dfly") {
        SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n",
                common_speculative_type_to_str(COMMON_SPECULATIVE_TYPE_DRAFT_DFLY21).c_str());
        return { COMMON_SPECULATIVE_TYPE_DRAFT_DFLY21 };
    }
    if (arch != "dflash") {
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str()));

        if (gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // draft-dflash runs every DFlash family draft, the head of the loaded draft picks the driver
    const auto type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

static bool common_speculative_is_copy_lock_target(common_speculative_type t) {
    return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLY21  ||
           t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
           t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
}

static int32_t common_speculative_copy_lock_default_max(common_speculative_type t) {
    switch (t) {
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLY21:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            return 8;
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
        default:
            return 16;
    }
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;
    const bool copy_lock_on = chonk::suffix_copy_lock_enabled();

    for (const auto type : spec->types) {
        if (is_model_draft_type(type)) {
            n_max = std::max({n_max, spec->draft.n_max, spec->draft.mtp_tail_cap, spec->draft.pattern_tail_cap});
            if (copy_lock_on &&
                    (common_speculative_is_copy_lock_target(type) ||
                     type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)) {
                const auto cfg = chonk::suffix_anchor_config_from_env(
                        common_speculative_copy_lock_default_max(type));
                n_max = std::max(n_max, cfg.max_copy_draft);
            }
            continue;
        }
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
            default:
                break;
        }
    }

    return n_max;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }

    if (!spec->suffix_anchors.empty()) {
        n_max = std::max(n_max, spec->suffix_anchors[0].config().max_copy_draft);
    }

    return n_max;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;

    if (has_draft) {
        // default to global devices value
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;

        // a draft pinned to a single device doesn't need the meta wrapper an inherited -sm tensor would give it
        // (the device list is null-terminated, so a single device means size 2)
        const size_t n_devs = std::count_if(params_spec.devices.begin(), params_spec.devices.end(),
                [](ggml_backend_dev_t d) { return d != nullptr; });
        if (n_devs == 1) {
            result.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    if (params_spec.n_ubatch > 0) {
        result.n_ubatch = params_spec.n_ubatch;
    }

    // the MoE cache is only used by the target context
    result.moe_cache_size = 0;
    result.moe_cache_fit  = false;

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLY21;
        });
    if (has_block_draft) {
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DSpark n_max -> +1 covers both
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        result.n_outputs_max = params.n_parallel * per_seq;
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }

    // the draft context holds as many tokens per sequence as the target context
    cparams.n_ctx = llama_n_ctx(ctx_tgt);

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        llama_model * model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        // the DFlash family types share the draft context, so one run uses at most one of them
        const uint32_t dflash_configs = enabled_configs & (
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)  | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) |
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR) |
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLY21));
        if (dflash_configs & (dflash_configs - 1)) {
            throw std::runtime_error("draft-dflash, draft-dflash2, draft-dspark, draft-lilicorr and draft-dfly21 cannot be combined");
        }

        auto add_config_if_enabled = [&](common_speculative_type type, bool available = true) {
            if (available && (enabled_configs & (1u << type))) {
                configs.emplace_back(type, params);
            }
        };

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 14);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);

        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP,      params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,  params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR, params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLY21,   params.draft.ctx_dft != nullptr);
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    if (params.draft.full_block) {
        for (const common_speculative_config & config : configs) {
            if (!common_speculative_type_is_dflash_family(config.type)) {
                LOG_WRN("%s: --spec-draft-full-block is only supported by DFlash2 draft models; '%s' keeps its baseline block geometry\n",
                        __func__, common_speculative_type_to_str(config.type).c_str());
                break;
            }
        }
    }

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLY21: {
                if (!llama_chonk_model_is_dfly21(llama_get_model(config.params.draft.ctx_dft))) {
                    throw std::runtime_error("--spec-type draft-dfly21 requires a hy_v4_flash_dfly draft model");
                }
                impls.push_back(std::make_unique<common_speculative_impl_draft_dfly21>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: {
                common_speculative_type type_model = COMMON_SPECULATIVE_TYPE_NONE;
                switch (llama_model_dflash_variant(llama_get_model(config.params.draft.ctx_dft))) {
                    case LLAMA_DFLASH_VARIANT_DFLASH:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;   break;
                    case LLAMA_DFLASH_VARIANT_DFLASH2:  type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;  break;
                    case LLAMA_DFLASH_VARIANT_DSPARK:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;   break;
                    case LLAMA_DFLASH_VARIANT_LILICORR: type_model = COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR; break;
                    case LLAMA_DFLASH_VARIANT_NONE:     break;
                }
                if (type_model == COMMON_SPECULATIVE_TYPE_NONE) {
                    throw std::runtime_error(string_format("--spec-type %s requires a DFlash draft model",
                            common_speculative_type_to_str(config.type).c_str()));
                }

                // draft-dflash runs every DFlash family draft, the other types must match the head of the draft
                if (config.type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH && config.type != type_model) {
                    throw std::runtime_error(string_format("--spec-type %s does not match the draft model: use %s",
                            common_speculative_type_to_str(config.type).c_str(), common_speculative_type_to_str(type_model).c_str()));
                }

                switch (type_model) {
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dspark>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash2>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_lilicorr>(config.params, n_seq));
                        break;
                    default:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                        break;
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                impls.push_back(create_state_ngram_cache(config, n_seq));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    // the n-gram drafters ignore p_min, and DSpark uses it as the cutoff of its confidence head
    const bool uses_p_min = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        switch (impl->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                return false;
            default:
                return true;
        }
    });

    if (params.draft.probabilistic && params.draft.p_min > 0.0f && uses_p_min) {
        LOG_WRN("%s: --spec-draft-p-min %.2f stops sampled drafts early, consider setting it to 0 with --spec-draft-sampling probabilistic\n",
                __func__, (double) params.draft.p_min);
    }

    common_speculative_ptr result(new common_speculative {
        /* .dparams     = */ common_speculative_draft_params_vec(n_seq),
        /* .impls       = */ std::move(impls),
        /* .impl_last   = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs = */ {},
        /* .ctx_tgt     = */ params.draft.ctx_tgt,
        /* .prof_rounds = */ common_speculative_impl::chonk_prof_enabled() ? std::vector<common_speculative_round_profile>(n_seq) : std::vector<common_speculative_round_profile>{},
    });

    if (params.suffix_hybrid) {
        if (chonk_cold::routing_config().preset || params.has_synth())
            throw std::runtime_error("suffix hybrid forbids near-tie acceptance and synthetic verification");
        if (result->impls.front()->type != COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE ||
                (params.draft.ctx_dft && (n_seq != 1 || result->impls.size() != 2)))
            throw std::runtime_error("invalid suffix hybrid configuration");
        result->suffix = static_cast<common_speculative_impl_ngram_simple *>(result->impls.front().get());
        result->lazy = params.draft.ctx_dft;
        if (result->lazy && result->impls.back()->type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP) {
            auto * m = static_cast<common_speculative_impl_draft_mtp *>(result->impls.back().get());
            if (m->chain_heads) throw std::runtime_error("suffix hybrid needs a single MTP head");
            if (m->is_mem_shared) result->lazy = nullptr; // stock process already skips decode
            else result->mtp = m;
        }
    }
    if (chonk::suffix_copy_lock_enabled()) {
        common_speculative_type wrapped_type = COMMON_SPECULATIVE_TYPE_NONE;
        for (const auto & impl : result->impls) {
            if (common_speculative_is_copy_lock_target(impl->type)) {
                wrapped_type = impl->type;
                break;
            }
        }
        if (wrapped_type != COMMON_SPECULATIVE_TYPE_NONE) {
            const auto cfg = chonk::suffix_anchor_config_from_env(
                    common_speculative_copy_lock_default_max(wrapped_type));
            result->suffix_anchors.assign(n_seq, chonk::SuffixAnchor(cfg));
            result->copy_lock_active.assign(n_seq, false);
            result->copy_lock_hit_buf.assign(n_seq, 0);
            SPC_INF("suffix copy-lock enabled for %s: min_len=%d, max_len=%d, max_draft=%d, window=%zu\n",
                    common_speculative_type_to_str(wrapped_type).c_str(),
                    cfg.min_len, cfg.max_len, cfg.max_copy_draft, cfg.max_window);
        }
    }
    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    if (params.draft.ctx_tgt) {
        llama_chonk_warn_swa_rollback(params.draft.ctx_tgt, n_max_effective);
    }
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

bool common_suffix_release(common_speculative * spec, llama_seq_id id) {
    if (!spec || !spec->suffix) return false;
    spec->suffix->suffix[id].release_request();
    spec->hit = false;
    const bool incomplete = !spec->deferred.ids.empty();
    spec->deferred = {};
    return incomplete;
}

void common_suffix_shift(common_speculative * spec, llama_seq_id id) {
    if (!spec || !spec->suffix) return;
    spec->catch_up();
    spec->suffix->suffix[id].reset({});
}

void chonk::draft_policy_begin_request(common_speculative * spec, int32_t /*id_slot*/) {
    if (spec == nullptr) {
        return;
    }
    bool any_fp = false;
    for (auto & impl : spec->impls) {
        if (impl->policy) { // one slot
            impl->policy->begin_request();
            impl->round = {};
            any_fp = any_fp || impl->policy->footprint_enabled();
        }
    }
    if (any_fp && spec->ctx_tgt != nullptr) {
        spec->moe_prev       = llama_chonk_get_moe_counters(spec->ctx_tgt);
        spec->moe_prev_valid = spec->moe_prev.valid;
    } else {
        spec->moe_prev       = {};
        spec->moe_prev_valid = false;
    }
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec && spec->suffix) {
        const char * session = std::getenv("CHONK_SUFFIX_EDIT_SESSION");
        const bool reuse = spec->suffix->suffix.size() == 1 && chonk_suffix::adaptive_w_enabled() &&
                           session && !std::strcmp(session, "1");
        spec->suffix->suffix[seq_id].begin_request(prompt, reuse);
    }
    if (spec == nullptr) {
        return;
    }

    if (seq_id >= 0 && (size_t) seq_id < spec->suffix_anchors.size()) {
        spec->suffix_anchors[seq_id].begin_request();
        spec->copy_lock_active[seq_id] = false;
    }

    chonk::draft_policy_begin_request(spec, seq_id);
    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    const bool prof_on = common_speculative_impl::chonk_prof_enabled() && !spec->prof_rounds.empty();
    const int64_t t0 = prof_on ? ggml_time_us() : 0;

    spec->round_rows += batch.size();
    if (batch.size() > 0 && spec->ctx_tgt != nullptr) {
        bool any_fp = false;
        for (const auto & impl : spec->impls) {
            if (impl->policy && impl->policy->footprint_enabled()) {
                any_fp = true;
                break;
            }
        }
        if (any_fp) {
            // The cache accessor synchronizes each backend before reading its pending counts.
            const llama_chonk_moe_counters cur = llama_chonk_get_moe_counters(spec->ctx_tgt);
            if (cur.valid) {
                if (spec->moe_prev_valid) {
                    chonk::ExpertFootprint fp;
                    const auto & prev = spec->moe_prev;
                    const auto delta = [](uint64_t a, uint64_t b) { return a >= b ? a - b : 0; };
                    fp.delta_vram_hits = delta(cur.hits, prev.hits);
                    fp.delta_miss_h2d_host = delta(cur.vram_miss_h2d_host, prev.vram_miss_h2d_host);
                    fp.delta_miss_h2d_carry = delta(cur.vram_miss_h2d_carry, prev.vram_miss_h2d_carry);
                    fp.delta_miss_nvme = delta(cur.vram_miss_nvme, prev.vram_miss_nvme);
                    fp.delta_nvme_bytes = delta(cur.nvme_bytes, prev.nvme_bytes);
                    fp.delta_h2d_bytes = delta(cur.h2d_bytes, prev.h2d_bytes);
                    fp.delta_psr_replaced = delta(cur.psr_replaced, prev.psr_replaced);
                    fp.verified_rows = batch.size();
                    fp.valid           = true;
                    for (auto & impl : spec->impls) {
                        if (impl->policy && impl->policy->footprint_enabled()) {
                            impl->policy->observe_footprint(fp);
                        }
                    }
                }
                spec->moe_prev       = cur;
                spec->moe_prev_valid = true;
            }
        }
    }
    if (spec->lazy && (spec->hit || !spec->deferred.ids.empty())) return spec->capture(batch);

    int32_t catchup_rows = 0, catchup_fwds = 0, h2d_rows = 0, d2h_rows = 0;
    bool dev_rows = false;
    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
        if (prof_on) {
            catchup_rows += impl->prof_catchup_rows;
            catchup_fwds += impl->prof_catchup_forwards;
            h2d_rows     += impl->prof_state_h2d_rows;
            d2h_rows     += impl->prof_state_d2h_rows;
            dev_rows      = dev_rows || impl->prof_dev_rows;
        }
    }

    if (prof_on) {
        const int64_t dt = ggml_time_us() - t0;
        for (auto & rp : spec->prof_rounds) {
            rp.n_catchup_rows     = catchup_rows;
            rp.n_catchup_forwards = catchup_fwds;
            rp.n_state_h2d_rows   = h2d_rows;
            rp.n_state_d2h_rows   = d2h_rows;
            rp.t_process_us       = dt;
            rp.dev_rows           = dev_rows;
        }
    }

    return result;
}

static bool common_speculative_trace_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("LLAMA_SPEC_TRACE");
        return env != nullptr && env[0] == '1' && env[1] == '\0';
    }();
    return enabled;
}

static bool common_speculative_wide_verify_cap_enabled() {
    static const bool enabled = []() {
        const char * exact_env = std::getenv("LLAMA_SPEC_NGRAM_EXACT");
        const char * wide_env  = std::getenv("LLAMA_SPEC_WIDE_VERIFY");
        return (exact_env != nullptr && std::strcmp(exact_env, "1") == 0) ||
               (wide_env  != nullptr && std::strcmp(wide_env,  "1") == 0);
    }();
    return enabled;
}

static std::vector<int> common_speculative_parse_buckets(const char * env) {
    std::vector<int> out;
    if (env == nullptr || *env == '\0') {
        return out;
    }
    const int max_bucket = common_speculative_wide_verify_cap_enabled() ? 63 : 1024;
    const char * p = env;
    while (*p != '\0') {
        while (*p == ' ' || *p == ',' || *p == ';') {
            ++p;
        }
        if (*p == '\0') {
            break;
        }
        char * end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) {
            break;
        }
        if (v > 0 && v <= max_bucket) {
            out.push_back((int) v);
        }
        p = end;
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

static bool common_speculative_is_ngram_type(common_speculative_type t) {
    return t == COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE  ||
           t == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K   ||
           t == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V ||
           t == COMMON_SPECULATIVE_TYPE_NGRAM_MOD     ||
           t == COMMON_SPECULATIVE_TYPE_NGRAM_CACHE;
}

// Compute max safe proposal count D such that verify width W = D + 1 satisfies:
//   W <= min(group_graph_limit, 64, n_rs_seq + 1) when explicit wide-verify/exact opt-in is enabled.
static int32_t common_speculative_verify_draft_cap(
        const llama_context * ctx_tgt,
        int32_t               dp_n_max,
        bool                  is_ngram) {
    if (!common_speculative_wide_verify_cap_enabled()) {
        return dp_n_max;
    }
    int32_t width_cap = 64;
    if (ctx_tgt != nullptr) {
        const uint32_t n_rs_seq = llama_n_rs_seq(ctx_tgt);
        if (n_rs_seq > 0) {
            width_cap = std::min<int32_t>(width_cap, (int32_t) n_rs_seq + 1);
        }
        const uint32_t g_lim = llama_moe_cache_graph_limit(ctx_tgt);
        if (g_lim > 0) {
            width_cap = std::min<int32_t>(width_cap, (int32_t) g_lim);
        } else if (is_ngram) {
            // In-graph MoE cache / borrowed bank unavailable -> skip wide exact-match, allow neural fallback
            return 0;
        }
    }
    int32_t draft_cap = std::max(0, width_cap - 1);
    if (dp_n_max > 0) {
        draft_cap = std::min(draft_cap, dp_n_max);
    }
    return draft_cap;
}

bool common_speculative_ngram_blocked(const common_speculative * spec) {
    if (spec == nullptr || spec->ctx_tgt == nullptr) {
        return false;
    }
    return std::any_of(spec->impls.begin(), spec->impls.end(), [&](const auto & impl) {
        return common_speculative_is_ngram_type(impl->type) &&
            common_speculative_verify_draft_cap(spec->ctx_tgt, 1, true) <= 0;
    });
}

static int common_speculative_bucket_draft_len(int len, int max_draft, bool is_ngram) {
    static const std::vector<int> verify_buckets = common_speculative_parse_buckets(std::getenv("LLAMA_SPEC_VERIFY_BUCKETS"));
    static const std::vector<int> mtp_buckets    = common_speculative_parse_buckets(std::getenv("LLAMA_SPEC_MTP_BUCKETS"));

    if (len <= 0) {
        return 0;
    }
    const bool cap_enabled = common_speculative_wide_verify_cap_enabled();
    if (cap_enabled && max_draft <= 0) {
        return 0;
    }
    const int capped = cap_enabled ? std::min(len, max_draft) : len;
    const auto & buckets = (!is_ngram && !mtp_buckets.empty()) ? mtp_buckets : verify_buckets;
    if (buckets.empty()) {
        return capped;
    }
    if (!cap_enabled && capped <= buckets.front()) {
        return capped;
    }
    int best = cap_enabled ? 0 : buckets.front();
    for (int b : buckets) {
        if (b <= capped) {
            best = b;
        } else {
            break;
        }
    }
    return best > 0 ? best : capped;
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    const bool prof_on = common_speculative_impl::chonk_prof_enabled() && !spec->prof_rounds.empty();
    if (prof_on) {
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            if (dparams[seq_id].drafting) {
                auto & rp = spec->prof_rounds[seq_id];
                rp.source           = "plain";
                rp.n_draft_raw      = 0;
                rp.n_draft_trunc    = 0;
                rp.n_draft_forwards = 0;
                rp.n_state_d2h_rows = 0;
                rp.t_draft_us       = 0;
                rp.ngram_reset      = false;
            }
        }
    }

    spec->round_rows = 0;

    std::vector<int32_t> saved_n_max(dparams.size(), -1);
    std::vector<bool>    saved_drafting(dparams.size(), false);
    std::vector<int32_t> eff_caps(dparams.size(), 0);

    const bool cap_enabled = common_speculative_wide_verify_cap_enabled();

    const llama_vocab * copy_lock_vocab =
            (!spec->suffix_anchors.empty() && spec->ctx_tgt != nullptr)
            ? llama_model_get_vocab(llama_get_model(spec->ctx_tgt))
            : nullptr;
    const auto is_copy_lock_stop = [copy_lock_vocab](int32_t tok) noexcept -> bool {
        return tok < 0 || (copy_lock_vocab != nullptr &&
                (llama_vocab_is_eog(copy_lock_vocab, tok) || llama_vocab_is_control(copy_lock_vocab, tok)));
    };
    auto & copy_lock_hit = spec->copy_lock_hit_buf;
    if (!spec->suffix_anchors.empty()) {
        if (copy_lock_hit.size() < dparams.size()) {
            copy_lock_hit.resize(dparams.size(), 0);
        }
        std::fill(copy_lock_hit.begin(), copy_lock_hit.begin() + dparams.size(), 0);
    }

    for (auto & impl : spec->impls) {
        const bool is_ngram      = common_speculative_is_ngram_type(impl->type);
        const bool try_copy_lock = !spec->suffix_anchors.empty() &&
                                   common_speculative_is_copy_lock_target(impl->type);
        int n_eligible = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];
            saved_n_max[seq_id]    = dp.n_max;
            saved_drafting[seq_id] = dp.drafting;
            if (!dp.drafting) {
                eff_caps[seq_id] = 0;
                continue;
            }
            if (!cap_enabled) {
                eff_caps[seq_id] = 0;
                n_eligible++;
                continue;
            }
            const int32_t cap = common_speculative_verify_draft_cap(spec->ctx_tgt, dp.n_max, is_ngram);
            eff_caps[seq_id] = cap;
            if (cap <= 0) {
                // Temporarily skip this drafter for seq_id while keeping saved_drafting=true for fallback
                dp.drafting = false;
                if (is_ngram && llama_moe_cache_graph_limit(spec->ctx_tgt) == 0) {
                    if (!spec->warned_ngram_cap) {
                        spec->warned_ngram_cap = true;
                        SPC_WRN("%s drafts are disabled: the target has a MoE cache without lookup in the graph (graph limit 0)\n",
                                common_speculative_type_to_str(impl->type).c_str());
                    }
                } else if (!spec->warned_width_cap) {
                    spec->warned_width_cap = true;
                    SPC_WRN("%s drafts are disabled: the target can verify only one token at a time (MoE cache graph limit %u, n_rs_seq %u)\n",
                            common_speculative_type_to_str(impl->type).c_str(),
                            llama_moe_cache_graph_limit(spec->ctx_tgt), llama_n_rs_seq(spec->ctx_tgt));
                }
                continue;
            }
            dp.n_max = cap;
            n_eligible++;
        }

        if (try_copy_lock) {
            std::fill(copy_lock_hit.begin(), copy_lock_hit.begin() + dparams.size(), 0);
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
                auto & dp = dparams[seq_id];
                if (!dp.drafting || dp.prompt == nullptr || dp.tree_margin >= 0) {
                    continue;
                }
                auto & anchor = spec->suffix_anchors[seq_id];
                int32_t cap = anchor.config().max_copy_draft;
                if (dp.n_max > 0) {
                    cap = std::min(cap, dp.n_max);
                }
                if (cap <= 0) {
                    continue;
                }
                const auto match = anchor.propose_vec(
                        dp.prompt->data(), dp.prompt->size(), dp.id_last, cap, *dp.result, is_copy_lock_stop);
                if (match.found && !dp.result->empty()) {
                    copy_lock_hit[seq_id] = 1;
                    dp.drafting = false; // skip neural draft forward pass for this seq
                    --n_eligible;
                }
            }
        }

        const int64_t t_impl0 = prof_on ? ggml_time_us() : 0;
        if (prof_on) {
            impl->prof_draft_forwards = 0;
            impl->prof_state_d2h_rows = 0;
            impl->prof_ngram_reset    = false;
        }
        if (n_eligible > 0) {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            if (spec->lazy && impl.get() != spec->suffix) spec->catch_up();
            impl->draft(dparams);
            impl->n_call_draft++;
        }
        const int64_t dt_impl = (prof_on && n_eligible > 0) ? (ggml_time_us() - t_impl0) : 0;

        // restore original flags/limits for sequences skipped above
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];
            dp.n_max = saved_n_max[seq_id];
            if (cap_enabled && saved_drafting[seq_id] && eff_caps[seq_id] <= 0) {
                dp.drafting = true;
            }
            if (try_copy_lock && copy_lock_hit[seq_id]) {
                dp.drafting = true;
            }
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (prof_on && (!cap_enabled || eff_caps[seq_id] > 0)) {
                auto & rp = spec->prof_rounds[seq_id];
                rp.t_draft_us       += dt_impl;
                rp.n_draft_forwards += impl->prof_draft_forwards;
                rp.n_state_d2h_rows += impl->prof_state_d2h_rows;
                rp.ngram_reset       = rp.ngram_reset || impl->prof_ngram_reset;
            }

            auto & result = *dp.result;

            // a new draft has been sampled
            if (!result.empty()) {
                const size_t n_draft_raw = result.size();
                const int32_t cap = eff_caps[seq_id];

                if (cap > 0 && (int32_t) result.size() > cap) {
                    SPC_DBG("truncating draft from %zu to verify cap %d tokens\n", result.size(), cap);
                    result.resize(cap);

                    // trim the candidates only if the drafter produced them (n-gram drafters do not)
                    if (dp.result_q && !dp.result_q->empty()) {
                        dp.result_q->resize(cap);
                    }
                }

                if (!result.empty()) {
                    const int bucketed = impl->fixed_verify ? (int) result.size() :
                            common_speculative_bucket_draft_len((int) result.size(), cap, is_ngram);
                    if (bucketed < (int) result.size()) {
                        SPC_DBG("bucketing draft from %zu to %d tokens (cap=%d)\n", result.size(), bucketed, cap);
                        result.resize(bucketed);
                        if (dp.result_q && (int) dp.result_q->size() > bucketed) {
                            dp.result_q->resize(bucketed);
                        }
                    }
                }

                if (dp.result_q != nullptr) {
                    auto & result_q = *dp.result_q;
                    GGML_ASSERT(result_q.empty() || result_q.size() == result.size());
                }

                if (result.size() != n_draft_raw) {
                    impl->on_draft_truncated(seq_id, result.size());
                    if (try_copy_lock && copy_lock_hit[seq_id]) {
                        spec->suffix_anchors[seq_id].on_draft_truncated(result.size());
                    }
                    impl->n_trunc_drafts++;
                    impl->n_trunc_tokens += (n_draft_raw - result.size());
                }

                if (!result.empty()) {
                    dp.drafting = false;
                    spec->round_drafted = (int32_t) result.size();
                    if (!spec->copy_lock_active.empty()) {
                        spec->copy_lock_active[seq_id] = try_copy_lock && copy_lock_hit[seq_id];
                    }

                    if (common_speculative_trace_enabled()) {
                        fprintf(stderr, "SPEC_TRACE draft seq=%d impl=%s hist=%zu raw=%zu bucketed=%zu truncated=%d\n",
                                (int) seq_id,
                                (try_copy_lock && copy_lock_hit[seq_id]) ? "suffix-copy-lock" : common_speculative_type_to_str(impl.get()->type).c_str(),
                                dp.prompt->size(), n_draft_raw, result.size(), result.size() != n_draft_raw ? 1 : 0);
                    }
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();
                    if (spec->lazy) spec->hit = impl.get() == spec->suffix;

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();

                    if (prof_on) {
                        auto & rp = spec->prof_rounds[seq_id];
                        rp.source        = (try_copy_lock && copy_lock_hit[seq_id])
                                ? "suffix-copy-lock"
                                : (impl.get() == spec->suffix ? "suffix" : common_speculative_type_to_str(impl.get()->type));
                        rp.n_draft_raw   = (int32_t) n_draft_raw;
                        rp.n_draft_trunc = (int32_t) result.size();
                    }
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    const bool prof_on = common_speculative_impl::chonk_prof_enabled() && !spec->prof_rounds.empty();
    const int64_t t0 = prof_on ? ggml_time_us() : 0;
    if (prof_on) {
        impl->prof_state_d2h_rows = 0;
        impl->prof_ngram_reset    = false;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        if (common_speculative_trace_enabled()) {
            fprintf(stderr, "SPEC_TRACE accept seq=%d impl=%s n_accepted=%u\n",
                    (int) seq_id, common_speculative_type_to_str(impl->type).c_str(), (unsigned) n_accepted);
        }
        // a tree round verifies extra rows without a replay
        const bool linear = spec->dparams.size() == 1 && spec->dparams[0].tree_margin < 0;
        impl->n_learn = linear ? chonk::draft_accepted(n_accepted, spec->round_drafted, spec->round_rows) : n_accepted;
        bool copy_lock_used = false;
        if (seq_id >= 0 && (size_t) seq_id < spec->copy_lock_active.size() && spec->copy_lock_active[seq_id]) {
            copy_lock_used = true;
            spec->copy_lock_active[seq_id] = false;
            spec->suffix_anchors[seq_id].observe_accept(n_accepted);
        }
        impl->accept(seq_id, n_accepted, copy_lock_used);
        impl->n_call_accept++;
    }

    if (prof_on && seq_id >= 0 && seq_id < (llama_seq_id) spec->prof_rounds.size()) {
        auto & rp = spec->prof_rounds[seq_id];
        rp.n_accepted       = (int32_t) n_accepted;
        rp.t_accept_us      = ggml_time_us() - t0;
        rp.n_state_d2h_rows += impl->prof_state_d2h_rows;
        rp.ngram_reset       = rp.ngram_reset || impl->prof_ngram_reset;
    }

    if (spec->suffix && impl == spec->suffix) {
        spec->suffix->suffix[seq_id].observe_accept(n_accepted);
    }
    if (spec->hit) {
        // Seed and accepted prefix only. The sampled correction is next round's seed.
        spec->deferred.trim(spec->dparams[seq_id].pos0 + 1 + n_accepted);
        spec->hit = false;
        return;
    }
    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            if (prof_on) {
                impl_other->prof_state_d2h_rows = 0;
            }
            impl_other->accept(seq_id, n_accepted, true);
            if (prof_on && seq_id >= 0 && seq_id < (llama_seq_id) spec->prof_rounds.size()) {
                spec->prof_rounds[seq_id].n_state_d2h_rows += impl_other->prof_state_d2h_rows;
            }
        }
    }
}

void common_speculative_profile_reset(common_speculative * spec, llama_seq_id seq_id) {
    if (spec == nullptr || spec->prof_rounds.empty()) {
        return;
    }
    if (seq_id >= 0 && seq_id < (llama_seq_id) spec->prof_rounds.size()) {
        spec->prof_rounds[seq_id] = {};
    }
}

bool common_speculative_profile_get_round(const common_speculative * spec, llama_seq_id seq_id, common_speculative_round_profile * out) {
    if (spec == nullptr || out == nullptr || spec->prof_rounds.empty()) {
        return false;
    }
    if (seq_id < 0 || seq_id >= (llama_seq_id) spec->prof_rounds.size()) {
        return false;
    }
    *out = spec->prof_rounds[seq_id];
    return true;
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        const std::string str_extra = impl->extra_stats();
        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu, #trunc(d,t) = (%zu, %zu)%s%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                impl->n_trunc_drafts,
                impl->n_trunc_tokens,
                str_extra.c_str(),
                str_stats.c_str(),
                str_perf.c_str());
    }

    if (!spec->suffix_anchors.empty()) {
        uint64_t drafts = 0, skips = 0, tokens = 0, accepted = 0, locks = 0, unlocks = 0;
        for (const auto & a : spec->suffix_anchors) {
            drafts   += a.copy_lock_drafts;
            skips    += a.copy_lock_skips;
            tokens   += a.copy_lock_tokens;
            accepted += a.copy_lock_accepted_tokens;
            locks    += a.copy_lock_locks;
            unlocks  += a.copy_lock_unlocks;
        }
        SPC_TRC("statistics %16s: #drafts = %" PRIu64 ", #skips = %" PRIu64 ", #tokens = %" PRIu64
                ", #accepted = %" PRIu64 ", #locks = %" PRIu64 ", #unlocks = %" PRIu64 "\n",
                "suffix-copy-lock", drafts, skips, tokens, accepted, locks, unlocks);
    }
}
