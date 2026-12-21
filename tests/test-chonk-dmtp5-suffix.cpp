// Standalone C++17 test for V2-DMTP5-SUFFIX-01:
//   - Confidence-gated adaptive chained MTP (CHONK_MTP_ADAPTIVE_N / CHONK_MTP_P_MIN)
//   - Suffix propose_after() tail extension up to 23 tokens (anchor + draft <= 24, mmq-few)
//   - Exact greedy verification bit-identical parity across synthetic sequences
//   - Multi-user (-np 8/16/32) draft width and RS snapshot caps
//
// Build (MSVC): cl /nologo /W3 /EHsc /std:c++17 tests/test-chonk-dmtp5-suffix.cpp
// Build (GCC/Clang): c++ -std=c++17 -Wall -Wextra tests/test-chonk-dmtp5-suffix.cpp

#include "../src/chonk-dmtp.h"
#include "../src/chonk-multiuser.h"
#include "../common/chonk_suffix_hybrid.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

static int g_checks = 0;
static int g_fails  = 0;

static void check(bool ok, const char * msg) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL [%d]: %s\n", g_checks, msg);
        ++g_fails;
    }
}

struct mtp_sim_result {
    chonk_suffix::tokens draft;
    int forward_steps = 0;
};

// Mirrors common_speculative_impl_draft_mtp adaptive confidence gating loop.
static mtp_sim_result run_adaptive_mtp(
        const std::vector<int32_t> & cand_ids,
        const std::vector<float>   & cand_probs,
        int32_t seq_cap,
        float   p_min,
        float   keep_p = 0.45f) {
    mtp_sim_result res;
    if (seq_cap <= 0) {
        return res;
    }
    const float eff_keep = std::min(keep_p, p_min);
    float cum_p = 1.0f;
    const int steps = std::min<int>((int) cand_ids.size(), (int) cand_probs.size());
    for (int step = 0; step < steps; ++step) {
        res.forward_steps++;
        const float p = cand_probs[(size_t) step];
        if (!chonk_dmtp::keep((int) res.draft.size(), 2, p, eff_keep)) {
            break;
        }
        res.draft.push_back(cand_ids[(size_t) step]);
        cum_p *= p;
        const int depth = (int) res.draft.size();
        if (depth >= seq_cap) {
            break;
        }
        if (!chonk_dmtp::should_chain(depth, seq_cap, p, cum_p, p_min)) {
            break;
        }
    }
    return res;
}

static void test_env_parsers() {
    using namespace chonk_dmtp;
    check(adaptive_n_max(nullptr) == 0, "adaptive_n null -> 0");
    check(adaptive_n_max("") == 0, "adaptive_n empty -> 0");
    check(adaptive_n_max("0") == 0, "adaptive_n 0 -> 0");
    check(adaptive_n_max("1") == 5, "adaptive_n 1 -> 5");
    check(adaptive_n_max("2") == 2, "adaptive_n 2 -> 2");
    check(adaptive_n_max("4") == 4, "adaptive_n 4 -> 4");
    check(adaptive_n_max("5") == 5, "adaptive_n 5 -> 5");
    check(adaptive_n_max("9") == 5, "adaptive_n 9 clamped to 5");
    check(adaptive_n_max("-3") == 0, "adaptive_n negative rejected");
    check(adaptive_n_max("5x") == 0, "adaptive_n trailing junk rejected");

    check(std::fabs(adaptive_p_min(nullptr) - 0.55f) < 1e-6f, "p_min default 0.55");
    check(std::fabs(adaptive_p_min("0.60") - 0.60f) < 1e-6f, "p_min 0.60");
    check(std::fabs(adaptive_p_min("1.50") - 1.0f) < 1e-6f, "p_min clamped <= 1");
    check(std::fabs(adaptive_p_min("-0.10") - 0.0f) < 1e-6f, "p_min clamped >= 0");
    check(std::fabs(adaptive_p_min("bad") - 0.55f) < 1e-6f, "p_min invalid -> fallback");

    check(suffix_extend_cap(nullptr) == 0, "suffix_ext null -> 0");
    check(suffix_extend_cap("") == 0, "suffix_ext empty -> 0");
    check(suffix_extend_cap("0") == 0, "suffix_ext 0 -> 0");
    check(suffix_extend_cap("1") == 23, "suffix_ext 1 -> 23 (anchor+23=24)");
    check(suffix_extend_cap("12") == 12, "suffix_ext 12 -> 12");
    check(suffix_extend_cap("23") == 23, "suffix_ext 23 -> 23");
    check(suffix_extend_cap("64") == 23, "suffix_ext 64 clamped to 23");
    check(suffix_extend_cap("-5") == 0, "suffix_ext negative rejected");
    check(suffix_extend_cap("23x") == 0, "suffix_ext trailing junk rejected");
}

static void test_confidence_gating() {
    const std::vector<int32_t> ids = { 10, 20, 30, 40, 50, 60 };

    // Low-p on token 0 (< 0.55): halts immediately after 1 forward pass, zero wasted chain steps.
    {
        const auto r = run_adaptive_mtp(ids, { 0.42f, 0.95f, 0.95f, 0.95f, 0.95f }, 5, 0.55f);
        check(r.draft.size() == 1 && r.draft[0] == 10, "low-p token 0 keeps 1 token and halts");
        check(r.forward_steps == 1, "low-p token 0 pays zero extra draft forwards");
    }

    // Very low-p on token 0 (< 0.20): dropped before verify, 0 drafted tokens.
    {
        const auto r = run_adaptive_mtp(ids, { 0.12f, 0.99f, 0.99f, 0.99f, 0.99f }, 5, 0.55f);
        check(r.draft.empty(), "very low-p token 0 dropped");
        check(r.forward_steps == 1, "very low-p token 0 runs only 1 forward");
    }

    // High-p token 0, low-p token 1: halts immediately at depth 2.
    {
        const auto r = run_adaptive_mtp(ids, { 0.88f, 0.50f, 0.99f, 0.99f, 0.99f }, 5, 0.55f);
        check(r.draft.size() == 2 && r.draft[0] == 10 && r.draft[1] == 20, "halts at depth 2 when p1 < p_min");
        check(r.forward_steps == 2, "no wasted 3rd draft forward after p1 < p_min");
    }

    // High-p all the way: chains cleanly up to n=5.
    {
        const auto r = run_adaptive_mtp(ids, { 0.92f, 0.89f, 0.85f, 0.91f, 0.87f, 0.95f }, 5, 0.55f);
        check(r.draft.size() == 5, "high-p tokens chain cleanly to n=5");
        check(r.forward_steps == 5, "n=5 takes exactly 5 forward steps");
        check((r.draft == chonk_suffix::tokens{ 10, 20, 30, 40, 50 }), "chained token order preserved");
    }

    // Moderate p=0.58 decays cumulative confidence < 0.20 before depth 5 and stops early.
    {
        const auto r = run_adaptive_mtp(ids, { 0.58f, 0.58f, 0.58f, 0.58f, 0.58f }, 5, 0.55f);
        // 0.58^1=0.58, 0.58^2=0.336, 0.58^3=0.195 < 0.20 -> stops at depth 3.
        check(r.draft.size() == 3 && r.forward_steps == 3, "cum_p < 0.20 halts chaining at depth 3");
    }

    // NaN probability never chains.
    {
        const float nan_f = std::numeric_limits<float>::quiet_NaN();
        check(!chonk_dmtp::should_chain(1, 5, nan_f, 0.9f, 0.55f), "NaN p_top1 rejected");
        check(!chonk_dmtp::should_chain(1, 5, 0.9f, nan_f, 0.55f), "NaN cum_p rejected");
    }
}

static void test_suffix_tail_extension() {
    using namespace chonk_suffix;

    // Build a prompt containing a 28-token code block after a 3-token trigger {101, 102, 103}.
    tokens tape = { 1, 2, 3, 4, 5, 101, 102, 103 };
    for (int i = 0; i < 28; ++i) {
        tape.push_back(200 + i);
    }
    // Add unrelated trailing context so the current position is NOT at the block.
    for (int i = 0; i < 12; ++i) {
        tape.push_back(900 + i);
    }

    suffix_ring ring;
    ring.reset(tape);

    // MTP drafts 3 tokens {101, 102, 103} after seed 500 -> suffix_ring extends up to cap=23!
    tokens draft = { 101, 102, 103 };
    const size_t order = ring.propose_after(tape, 500, draft, 23, false, 1, 23);
    check(order == 3, "3-gram after MTP draft matched");
    check(draft.size() == 23, "extended wave cleanly capped to 23 (anchor+draft=24 <= mmq-few)");
    check(draft[0] == 101 && draft[1] == 102 && draft[2] == 103, "original MTP prefix preserved");
    check(draft[3] == 200 && draft[22] == 219, "suffix tokens appended seamlessly without duplicating 103");

    // Passing huge cap=99 and hard_cap=99 STILL strictly caps to 23 (M <= 24).
    tokens draft_big = { 101, 102, 103 };
    check(ring.propose_after(tape, 500, draft_big, 99, false, 1, 99) == 3, "oversized cap still matches");
    check(draft_big.size() == 23, "hard cap strictly enforces <= 23 tokens");

    // Legacy hard_cap=7 still caps at 7 for backwards compatibility.
    tokens draft_legacy = { 101, 102, 103 };
    check(ring.propose_after(tape, 500, draft_legacy, 23) == 3, "default hard_cap matches");
    check(draft_legacy.size() == 7, "default hard_cap preserves legacy cap 7");

    // 5-gram precedence over 3-gram when both exist in tape.
    tokens tape5 = { 10, 20, 30, 40, 50, 777, 778, 779, 99, 30, 40, 50, 888, 889, 890, 55, 56 };
    ring.reset(tape5);
    tokens d5 = { 30, 40, 50 };
    // tape5 ends {55, 56}, seed=20 -> Wait: seed=20 gives {56, 20, 30, 40, 50} (not 5-gram {10,20,30,40,50}).
    // Append 10 to tape5 so {10, 20, 30, 40, 50} is a true 5-gram across tape + seed + draft!
    tape5.push_back(10);
    ring.sync(tape5);
    const size_t ord5 = ring.propose_after(tape5, 20, d5, 6, false, 1, 23);
    check(ord5 == 5, "5-gram takes priority over shorter 3-gram");
    check(d5.size() == 6 && d5[3] == 777 && d5[4] == 778 && d5[5] == 779, "5-gram picks exact 5-gram continuation");

    // Cap smaller than existing draft leaves draft untouched.
    tokens d_full = { 101, 102, 103, 200, 201 };
    check(ring.propose_after(tape, 500, d_full, 5, false, 1, 23) == 0, "cap == draft.size() appends nothing");
    check(d_full.size() == 5, "draft unchanged when already at cap");
}

// Deterministic synthetic target oracle: depends ONLY on committed history + seed.
static int32_t target_oracle(const chonk_suffix::tokens & hist, int32_t seed, uint32_t mode) {
    // Mode 1 (code-edit/repetitive): if the last 4 tokens occurred earlier in hist, repeat continuation.
    if (mode == 1 && hist.size() >= 6) {
        for (size_t i = hist.size() - 1; i >= 4; --i) {
            if (hist[i - 1] == seed &&
                    hist[i - 2] == hist[hist.size() - 1] &&
                    hist[i - 3] == hist[hist.size() - 2] &&
                    hist[i - 4] == hist[hist.size() - 3]) {
                return hist[i];
            }
        }
    }
    // Mode 2 (warm): deterministic low-entropy pattern with periodic jumps.
    if (mode == 2) {
        if ((hist.size() % 17) < 12) {
            return 1000 + int32_t((seed + 1) % 32);
        }
    }
    // Cold/general deterministic hash over last 3 tokens + seed.
    uint32_t h = 2166136261u ^ (uint32_t) seed;
    const size_t n = std::min<size_t>(hist.size(), 3);
    for (size_t i = 0; i < n; ++i) {
        h = (h ^ (uint32_t) hist[hist.size() - 1 - i]) * 16777619u;
    }
    return 100 + int32_t(h % 256u);
}

// Exact greedy verifier: given [seed, draft[0..D-1]], target computes exact argmax at every position.
static std::vector<int32_t> exact_greedy_verify(
        const chonk_suffix::tokens & committed,
        int32_t seed,
        const chonk_suffix::tokens & draft,
        uint32_t mode) {
    chonk_suffix::tokens running = committed;
    std::vector<int32_t> accepted;
    int32_t cur = seed;
    for (size_t i = 0; i < draft.size(); ++i) {
        const int32_t tgt = target_oracle(running, cur, mode);
        accepted.push_back(tgt);
        running.push_back(cur);
        if (tgt != draft[i]) {
            return accepted; // exact rejection: emit target correction and stop
        }
        cur = draft[i];
    }
    // All draft tokens accepted: emit bonus token from final position.
    accepted.push_back(target_oracle(running, cur, mode));
    return accepted;
}

static void test_exact_greedy_parity() {
    using namespace chonk_suffix;

    // 18 diverse synthetic sequences across cold (mode 0), code-edit (mode 1), and warm (mode 2).
    double sum_tau_mtp2   = 0.0;
    double sum_tau_dmtp5s = 0.0;
    int    code_warm_seqs = 0;

    for (uint32_t seq_idx = 0; seq_idx < 18; ++seq_idx) {
        const uint32_t mode = seq_idx % 3;
        tokens prompt;
        for (int i = 0; i < 48; ++i) {
            if (mode == 1) {
                // Code-like prompt with reusable 18-token blocks.
                prompt.push_back(300 + ((i + (int) seq_idx * 3) % 24));
            } else if (mode == 2) {
                prompt.push_back(1000 + ((i + (int) seq_idx) % 32));
            } else {
                prompt.push_back(100 + int32_t(((seq_idx + 1) * 37u + (uint32_t) i * 17u) % 256u));
            }
        }
        const int32_t initial_seed = 400 + (int32_t) seq_idx;
        constexpr int N_GEN = 128;

        // 1. M=1 exact baseline reference.
        tokens ref_out;
        {
            tokens hist = prompt;
            int32_t cur = initial_seed;
            while ((int) ref_out.size() < N_GEN) {
                const int32_t tok = target_oracle(hist, cur, mode);
                ref_out.push_back(tok);
                hist.push_back(cur);
                cur = tok;
            }
        }

        // 2. Test multiple draft configs: mtp2, adaptive5, adaptive5+suffix23, adversarial noisy drafts.
        struct cfg_t { int32_t mtp_n; int32_t tail_cap; float p_min; bool noisy; };
        const cfg_t configs[] = {
            { 2,  0, 0.55f, false },
            { 5,  0, 0.55f, false },
            { 5, 23, 0.55f, false },
            { 5, 23, 0.60f, true  },
            { 4, 16, 0.45f, true  },
        };

        for (size_t ci = 0; ci < sizeof(configs) / sizeof(configs[0]); ++ci) {
            const auto & cfg = configs[ci];
            tokens hist = prompt;
            tokens gen;
            int32_t cur = initial_seed;
            suffix_ring ring;
            ring.reset(hist);

            int waves = 0;
            int max_verify_m = 0;
            uint32_t rng = 0x9e3779b9u ^ (seq_idx * 2654435761u) ^ (uint32_t) (ci * 97u);
            auto next_rng = [&]() -> uint32_t {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                return rng;
            };

            while ((int) gen.size() < N_GEN) {
                const int32_t rem = N_GEN - (int32_t) gen.size() - 1;
                tokens draft;
                if (rem > 0) {
                    const int32_t tail_cap = cfg.tail_cap > 0
                        ? chonk_dmtp::resolve_tail_cap(1, cfg.tail_cap, rem, 23, 24)
                        : 0;
                    ring.sync(hist);

                    // Strong 8-gram check first when suffix extension is enabled.
                    bool used_strong = false;
                    if (tail_cap > 0) {
                        used_strong = ring.propose_after(hist, cur, draft, (size_t) tail_cap, true, 1, (size_t) cfg.tail_cap) > 0;
                    }

                    if (!used_strong) {
                        // Simulate MTP proposing up to cfg.mtp_n tokens with confidence gating.
                        std::vector<int32_t> cids;
                        std::vector<float>   cprobs;
                        tokens sim_h = hist;
                        int32_t sim_c = cur;
                        for (int k = 0; k < std::min(cfg.mtp_n, rem); ++k) {
                            const int32_t true_tok = target_oracle(sim_h, sim_c, mode);
                            const uint32_t r = next_rng() % 100u;
                            // Warm/code get high accuracy + high p; noisy mode injects mismatches to stress rollback!
                            const bool match = cfg.noisy ? (r < 60u) : (mode == 0 ? (r < 35u) : (r < 85u));
                            const int32_t proposed = match ? true_tok : (true_tok + 1 + (int32_t) (r % 7u));
                            const float prob = match ? (mode == 0 ? 0.50f : 0.88f) : 0.42f;
                            cids.push_back(proposed);
                            cprobs.push_back(prob);
                            sim_h.push_back(sim_c);
                            sim_c = proposed;
                        }
                        const auto mr = run_adaptive_mtp(cids, cprobs, std::min(cfg.mtp_n, rem), cfg.p_min);
                        draft = mr.draft;
                        if (tail_cap > 0 && !draft.empty()) {
                            ring.propose_after(hist, cur, draft, (size_t) tail_cap, false, 1, (size_t) cfg.tail_cap);
                        }
                    }
                }

                // Invariant: anchor + draft <= 24 (mmq-few max) ALWAYS!
                check((int32_t) draft.size() <= chonk_dmtp::MAX_SUFFIX_DRAFT, "draft.size() <= 23");
                max_verify_m = std::max(max_verify_m, 1 + (int) draft.size());

                const auto emitted = exact_greedy_verify(hist, cur, draft, mode);
                ++waves;
                for (int32_t tok : emitted) {
                    if ((int) gen.size() >= N_GEN) break;
                    gen.push_back(tok);
                    hist.push_back(cur);
                    cur = tok;
                }
            }

            check(max_verify_m <= 24, "verify width M = 1 + draft <= 24 (mmq-few)");
            check(gen == ref_out, "exact greedy verify is 100% bit-identical to M=1 baseline");

            if (mode != 0) {
                if (ci == 0) sum_tau_mtp2 += (double) N_GEN / (double) waves;
                if (ci == 2) sum_tau_dmtp5s += (double) N_GEN / (double) waves;
                if (ci == 2) ++code_warm_seqs;
            }
        }
    }

    const double mean_tau_mtp2   = sum_tau_mtp2 / (double) code_warm_seqs;
    const double mean_tau_dmtp5s = sum_tau_dmtp5s / (double) code_warm_seqs;
    check(mean_tau_dmtp5s > mean_tau_mtp2 * 1.4, "DMTP-5 + suffix significantly increases mean accepted wave tau");
}

static void test_multiuser_caps() {
    // Suffix tail extension MUST be disabled for any n_parallel > 1.
    for (int32_t np : { 2, 4, 8, 16, 32 }) {
        check(chonk_dmtp::resolve_tail_cap(np, 23, 23, 23, 32) == 0, "multi-user disables suffix tail extension");
    }

    // Single-user respects all bounds and never exceeds 23 (anchor+draft <= 24).
    check(chonk_dmtp::resolve_tail_cap(1, 23, 31, 31, 32) == 23, "np1 caps suffix tail at 23");
    check(chonk_dmtp::resolve_tail_cap(1, 64, 64, 64, 64) == 23, "np1 clamps >23 to 23");
    check(chonk_dmtp::resolve_tail_cap(1, 23, 12, 31, 32) == 12, "np1 respects dp.n_max");
    check(chonk_dmtp::resolve_tail_cap(1, 23, 31,  7, 32) ==  7, "np1 respects n_rs_seq");
    check(chonk_dmtp::resolve_tail_cap(1, 23, 31, 31, 16) == 15, "np1 respects graph_limit - 1");

    // Verify 24-col mmq-few dispatch for anchor + 23 = 24.
    check(chonk_mmid_dispatch(24, 860, false) == CHONK_MMID_MMQ_FEW, "M=24 stays inside mmq-few on sm_86");
    check(chonk_mmid_dispatch(24, 890, false) == CHONK_MMID_MMQ_FEW, "M=24 stays inside mmq-few on sm_89");
    check(chonk_mmid_dispatch(24, 1200, false) == CHONK_MMID_MMQ_FEW, "M=24 stays inside mmq-few on sm_120");

    // -np 8 / 16 / 32 multi-user draft caps & RS snapshot clamps from 4e8d99d remain strictly enforced.
    check(chonk_multiuser_draft_cap(8,  23) == 3, "np8 draft cap strictly <= 3");
    check(chonk_multiuser_draft_cap(16, 23) == 1, "np16 draft cap strictly <= 1");
    check(chonk_multiuser_draft_cap(32, 23) == 0, "np32 draft cap strictly == 0");
    check(chonk_multiuser_decode_width(8,  (uint32_t) chonk_multiuser_draft_cap(8,  23)) <= 32, "np8 width <= 32");
    check(chonk_multiuser_decode_width(16, (uint32_t) chonk_multiuser_draft_cap(16, 23)) <= 32, "np16 width <= 32");
    check(chonk_multiuser_decode_width(32, (uint32_t) chonk_multiuser_draft_cap(32, 23)) <= 32, "np32 width <= 32");

    check(chonk_clamp_n_rs_seq(8,  23, false) == 2, "np8 RS clamp stays 2");
    check(chonk_clamp_n_rs_seq(16, 23, false) == 1, "np16 RS clamp stays 1");
    check(chonk_clamp_n_rs_seq(32, 23, false) == 1, "np32 RS clamp stays 1");
}

int main() {
    test_env_parsers();
    test_confidence_gating();
    test_suffix_tail_extension();
    test_exact_greedy_parity();
    test_multiuser_caps();

    if (g_fails != 0) {
        std::fprintf(stderr, "test-chonk-dmtp5-suffix: %d/%d checks FAILED\n", g_fails, g_checks);
        return 1;
    }
    std::printf("test-chonk-dmtp5-suffix: PASS %d/%d checks\n", g_checks, g_checks);
    return 0;
}
