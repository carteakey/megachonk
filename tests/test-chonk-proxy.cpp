// C++17, link ggml-base. Synthetic recall is conditional on the active vocabulary.
#include "ggml-quants.h"
#include "chonk-proxy.h"
#include "../src/chonk-dmtp.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace chonk_proxy;

template<class Block>
static bool check_weights(void (*quant)(const float *, Block *, int64_t),
                          void (*dequant)(const Block *, float *, int64_t)) {
    constexpr int width = 3072;
    std::mt19937 gen(109);
    std::normal_distribution<float> rand;
    std::vector<Block> row(width/32);
    float w[width], ref[width], x[width];
    for (int r = 0; r < 64; ++r) {
        for (int i = 0; i < width; ++i) {
            w[i] = rand(gen);
            x[i] = rand(gen);
        }
        quant(w, row.data(), width);
        dequant(row.data(), ref, width);
        float a = 0, b = 0;
        for (int i = 0; i < width; ++i) {
            const float v = weight(row.data(), i);
            if (v != ref[i]) return false;
            a += x[i]*v;
            b += x[i]*ref[i];
        }
        if (a != b) return false;
    }
    return true;
}

// Mirror the device histogram passes and compare the cutoff to an independent partial sort.
static uint64_t cutoff(const std::vector<float> & scores) {
    unsigned rank = keep;
    uint64_t prefix = 0;
    for (int shift = 40; shift >= 0; shift -= 8) {
        unsigned bins[256] = {};
        for (int i = 0; i < active; ++i) {
            const auto k = key(scores[i], i);
            if ((k >> (shift+8)) == prefix) ++bins[(k >> shift) & 255];
        }
        prefix = (prefix << 8) | select_digit(bins, rank);
    }
    return prefix;
}

static bool edges() {
    int ring[recent];
    std::vector<int> prompt(recent+2);
    std::iota(prompt.begin(), prompt.end(), hot);
    prompt.insert(prompt.end(), {hot, 0, -1, hot});
    chonk_dmtp::seed_recent(ring, &prompt, hot);
    if (ring[0] != hot || ring[1] != hot+recent+1 || ring[recent-1] != hot+3) return false;
    chonk_dmtp::remember(ring, hot+3);
    chonk_dmtp::remember(ring, hot+recent+2);
    if (ring[0] != hot+recent+2 || ring[1] != hot+3 || ring[2] != hot || ring[recent-1] != hot+5) return false;
    chonk_dmtp::seed_recent(ring, nullptr, 1);
    if (std::count(ring, ring+recent, -1) != recent) return false;
    std::vector<float> scores(active, -1);
    if (cutoff(scores) != key(-1, keep-1)) return false;
    float exact[keep] = {}, out[2];
    int ids[keep];
    std::iota(ids, ids+keep, 1);
    std::reverse(ids, ids+keep);
    finish(exact, ids, out);
    if (out[0] != 1 || out[1] != 1.0f/keep) return false;
    exact[0] = 4;
    finish(exact, ids, out);
    return out[0] == keep && std::abs(out[1]-1/(1+(keep-1)*std::exp(-4.0))) < 2e-6;
}

template<int width>
static bool retrieval(float noise) {
    constexpr int vocab = 131072, trials = 100, groups = width/group;
    std::mt19937 gen(713);
    std::normal_distribution<float> rand;
    std::vector<float> rows(vocab*width);
    std::vector<block_q8_0> real(vocab*width/32);
    std::vector<uint32_t> codes(active*groups*words);
    std::vector<ggml_fp16_t> scales(active*groups);
    std::vector<int> ids(active);
    for (int r = 0; r < vocab; ++r) {
        float * w = rows.data() + r*width;
        for (int j = 0; j < width; ++j) w[j] = rand(gen);
        auto * q = real.data() + r*(width/32);
        quantize_row_q8_0_ref(w, q, width);
        dequantize_row_q8_0(q, w, width);
    }
    for (int i = 0; i < active; ++i) {
        ids[i] = i < hot ? i : hot + (i-hot)*181;
        for (int g = 0; g < groups; ++g) {
            pack(rows.data()+ids[i]*width+g*group, codes.data()+(i*groups+g)*words, scales[i*groups+g]);
        }
    }
    int hits = 0, agree = 0;
    std::vector<float> logits(vocab), scores(active);
    std::vector<std::pair<float,int>> candidates(active);
    for (int t = 0; t < trials; ++t) {
        // Noisy two-row retrieval, alternating frequent and recent anchors.
        const int a = ids[t%2 ? hot + gen()%recent : gen()%hot];
        const int b = ids[gen()%active];
        float x[width], dx[groups];
        int q[width];
        for (int g = 0; g < groups; ++g) {
            float peak = 0;
            for (int j = g*group; j < (g+1)*group; ++j) {
                x[j] = rows[a*width+j] + 0.75f*rows[b*width+j] + noise*rand(gen);
                peak = std::max(peak, std::abs(x[j]));
            }
            dx[g] = peak/127;
            for (int j = g*group; j < (g+1)*group; ++j) q[j] = int(std::nearbyint(x[j]*(127/peak)));
        }
        for (int r = 0; r < vocab; ++r) {
            float sum = 0;
            for (int j = 0; j < width; ++j) sum += x[j]*rows[r*width+j];
            logits[r] = sum;
        }
        const int best = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
        for (int i = 0; i < active; ++i) {
            float score = 0;
            for (int g = 0; g < groups; ++g) {
                int sum = 0;
                for (int j = 0; j < group; ++j) {
                    const int c = (codes[(i*groups+g)*words+j/16] >> (8*(j%4)+2*((j/4)%4))) & 3;
                    sum += (2*c-3)*q[g*group+j];
                }
                score += sum*dx[g]*ggml_fp16_to_fp32(scales[i*groups+g]);
            }
            scores[i] = score;
            candidates[i] = { -score, i };
        }
        std::partial_sort(candidates.begin(), candidates.begin()+keep, candidates.end());
        const auto last = candidates[keep-1];
        if (cutoff(scores) != key(-last.first, last.second)) return false;
        float exact[keep], out[2];
        int top[keep];
        for (int k = 0; k < keep; ++k) {
            const int id = ids[candidates[k].second];
            hits += id == best;
            float dot = 0;
            for (int j = 0; j < width; ++j) dot += x[j]*weight(real.data()+id*(width/32), j);
            if (dot != logits[id]) return false;
            exact[k] = dot;
            top[k] = id;
        }
        finish(exact, top, out);
        agree += int(out[0]) == best;
    }
    std::printf("131072 x %d: recall@64 %d/%d, exact top-1 %d/%d, %d candidate dots identical\n",
                width, hits, trials, agree, trials, keep*trials);
    return hits >= 98 && agree >= 98;
}

int main(int argc, char **) {
    if (!edges()) return 1;
    std::puts("Recent IDs, rollback, duplicates, tied cutoff, argmax tie and softmax passed");
    if (!check_weights(quantize_row_q8_0_ref, dequantize_row_q8_0) ||
        !check_weights(quantize_row_q6_K_ref, dequantize_row_q6_K) ||
        !check_weights(quantize_row_q3_K_ref, dequantize_row_q3_K)) return 2;
    std::puts("Q8_0/Q6_K/Q3_K: 192 x 3072 weights and row dots identical to ggml dequantization");
    if (!retrieval<256>(1.8f)) return 3;
    // Optional full-width fixture requires about 2 GiB.
    if (argc > 1 && !retrieval<3072>(5.5f)) return 4;
    return 0;
}
