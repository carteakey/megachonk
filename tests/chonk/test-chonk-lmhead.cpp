#include "ggml-chonk-lmhead.h"
#include <vector>

using namespace chonk_head;

int main() {
    GGML_ASSERT(table_bytes(262144, 3072) == 242u*1024*1024);
    for (int k : {32, 64, 96, 2048, 3072}) {
        std::vector<float> w(k);
        std::vector<uint32_t> bits((k+63)/64*4);
        std::vector<ggml_fp16_t> meta((k+63)/64*2);
        for (int mode = 0; mode < 4; ++mode) {
            for (int i = 0; i < k; ++i) {
                w[i] = mode == 0 ? 0 : mode == 1 ? -2 : mode == 2 ? float(i%4-2) : std::sin(float(i));
            }
            const stats s = pack_row(w.data(), k, bits.data(), meta.data());
            double err = 0, norm = 0;
            for (int i = 0; i < k; ++i) {
                const int q = bits[i/16] >> (2*(i%16)) & 3;
                if (mode == 2) GGML_ASSERT(q == i%4);
                const float a = ggml_fp16_to_fp32(meta[i/64*2])*q + ggml_fp16_to_fp32(meta[i/64*2+1]);
                err += (a-w[i])*(a-w[i]);
                norm += double(w[i])*w[i];
            }
            GGML_ASSERT(std::abs(std::sqrt(err/k)-s.rms) < 1e-6);
            GGML_ASSERT(std::abs(std::sqrt(norm)-s.norm) < 1e-5);
            if (mode < 3) GGML_ASSERT(s.rms == 0);
            // Simulate signed DP4A and its offset term, including the
            // padded half group. Compare against a direct float dot.
            double dot = 0, coarse = 0, x2 = 0, dx2 = 0;
            for (int g = 0; g < (k+63)/64; ++g) {
                int sum = 0, product = 0, direct = 0;
                for (int j = 0; j < 16; ++j) {
                    const unsigned fields = code_bytes(bits[4*g+j/4], j);
                    for (int b = 0; b < 4; ++b) {
                        const int i = 64*g + activation_index(j, b);
                        if (i >= k) continue;
                        const float x = std::cos(0.7f*i);
                        const int q = int(std::round(127*x));
                        const double delta = x - q/127.0;
                        dot += x*w[i];
                        x2 += x*x;
                        dx2 += delta*delta;
                        sum += q;
                        product += int((fields >> (8*b)) & 255)*q;
                    }
                }
                for (int i = g*64; i < std::min(k, (g+1)*64); ++i) {
                    direct += int((bits[i/16] >> (2*(i%16))) & 3)*int(std::round(127*std::cos(0.7f*i)));
                }
                GGML_ASSERT(product == direct);
                coarse += (ggml_fp16_to_fp32(meta[2*g])*product + ggml_fp16_to_fp32(meta[2*g+1])*sum)/127.0;
            }
            GGML_ASSERT(std::abs(dot-coarse) <= radius(s, k, float(std::sqrt(x2)), 0, 0, float(std::sqrt(dx2))));
            // The most adversarial activation is the residual itself.
            GGML_ASSERT(radius(s, k, float(std::sqrt(err)), 0, 0) >= err);
        }
    }
    GGML_ASSERT(!sparse(0) && sparse(1) && sparse(cap) && !sparse(cap+1));
    GGML_ASSERT(!margin_sigma(nullptr, "6") && !margin_sigma("exact", "6"));
    GGML_ASSERT(margin_sigma("sigma", nullptr) == 6 && margin_sigma("sigma", "4.5") == 4.5f);
    for (auto bad : {"0", "-1", "", "nan", "inf", "6x"}) GGML_ASSERT(!margin_sigma("sigma", bad));
    GGML_ASSERT(radius({1, 2}, 64, 1, 0, 0, 1, 6) == 16);
    // The winner can have a lower coarse score. Include endpoint ties,
    // negative maxima and all columns in a single union.
    for (int m = 1; m <= 4; ++m) {
        int count = 0;
        for (int r = 0; r < 4096; ++r) {
            bool admit = false;
            for (int t = 0; t < m; ++t) {
                const float score = r == t ? -1 : r == t+1 ? -3 : -4;
                const float err = r == t+1 ? 2 : 0;
                admit |= score + err >= threshold(-1, 0);
            }
            count += admit;
        }
        GGML_ASSERT(count == m+1);
    }
    // Exercise the same GGML dequantizers as the lazy CUDA table builder.
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
                      GGML_TYPE_F16, GGML_TYPE_BF16}) {
        constexpr int width = 3072;
        std::vector<float> w(width);
        std::vector<uint8_t> bytes(ggml_row_size(type, width));
        std::vector<uint32_t> codes(width/16);
        std::vector<ggml_fp16_t> meta(width/32);
        for (int i = 0; i < width; ++i) w[i] = std::sin(i*0.2f)*0.01f;
        GGML_ASSERT(ggml_quantize_chunk(type, w.data(), bytes.data(), 0, 1, width, nullptr) == bytes.size());
        ggml_get_type_traits(type)->to_float(bytes.data(), w.data(), width);
        const auto s = pack_row(w.data(), width, codes.data(), meta.data());
        double squared = 0;
        for (int i = 0; i < width; ++i) {
            const int q = codes[i/16] >> (2*(i%16)) & 3;
            const double d = ggml_fp16_to_fp32(meta[i/64*2]);
            const double z = ggml_fp16_to_fp32(meta[i/64*2+1]);
            const double diff = w[i] - (d*q+z);
            squared += diff*diff;
        }
        GGML_ASSERT(s.rms > 0 && std::abs(s.rms-std::sqrt(squared/width)) < 1e-8);
    }
    ggml_context * ctx = ggml_init({1024*1024, nullptr, true});
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
                      GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32}) {
        for (int m : {1, 4, 5}) {
            auto * w = ggml_new_tensor_2d(ctx, type, 3072, 65536);
            auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3072, m);
            auto * y = ggml_mul_mat(ctx, w, x);
            GGML_ASSERT(eligible(y) == (m <= 4 && type != GGML_TYPE_F32));
            GGML_ASSERT(y->op_params[slot] != tag);
            y->src[2] = x;
            GGML_ASSERT(!eligible(y));
        }
    }
    auto * raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 65536, 1);
    auto * scaled = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, raw, 1.0f/30)), 30);
    GGML_ASSERT(raw_head(scaled, 30) == raw && raw_head(scaled, 20) == nullptr);
    GGML_ASSERT(raw_head(raw, 0) == raw && !raw_head(raw, 30));
    GGML_ASSERT(threshold(300, 30) == 15 && threshold(-2, 30) == -INFINITY);
    GGML_ASSERT(threshold(10, 30) == 5 && threshold(0, 30) == -INFINITY);
    ggml_free(ctx);
    return 0;
}
