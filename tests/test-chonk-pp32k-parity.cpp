// Standalone C++17 check after applying both patches. Run once without flags,
// then with CHONK_SM120_MXFP4_W4A4=1 and the argument --w4a4.
#include "../src/chonk-superbatch.h"
#include "../ggml/src/ggml-cuda/chonk-mmq-prec.h"

#include <cstdio>

int main(int argc, char ** argv) {
    const bool w4a4 = argc == 2 && std::strcmp(argv[1], "--w4a4") == 0;
    int passed = 0;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL: %s\n", #expr); return 1; } ++passed; } while (0)
    using namespace chonk_pp;
    const auto width = reserve_width(2048, 32768, 36864, [](uint32_t) { return true; });
    CHECK(width == 16384);
    CHECK(prompt_width(2048, width, true, 0) == width);
    CHECK(prompt_width(2048, width, true, 1) == 2048);
    CHECK(prompt_width(2048, width, true, 32) == 2048);
    CHECK(prompt_width(2048, width, false, 1) == width);
    CHECK(prompt_width(2048, width, false, 2) == 2048);
    CHECK(prompt_width(2048, 0, true, 0) == 2048);

    // Simulate checkpoint breaks for a single 32K prompt.
    std::vector<int> breaks;
    for (int i = 1; i < 32768; ++i) {
        if (checkpoint_at(32768 - i, 32768, 2048, true)) {
            breaks.push_back(i);
        }
    }
    CHECK(breaks.size() == 1 && breaks[0] == 32764);
    CHECK(breaks[0] - int(width) == 16380);
    CHECK(checkpoint_at(2052, 32768, 2048, false));
    CHECK(checkpoint_at(4, 32768, 2048, false));
    CHECK(checkpoint_at(2, 2, 2048, false));

    constexpr int64_t MiB = 1024*1024, GiB = 1024*MiB;
    CHECK(fit_margin(2560*MiB, 24*GiB, true) == 2560*MiB);
    CHECK(fit_margin(2560*MiB, 28*GiB-1, true) == 4096*MiB);
    CHECK(fit_margin(2560*MiB, 28*GiB, true) == 7680*MiB);
    CHECK(fit_margin(8192*MiB, 32*GiB, true) == 8192*MiB);
    CHECK(fit_margin(2560*MiB, 32*GiB, false) == 2560*MiB);

    CHECK(chonk_mmq_prec(GGML_TYPE_MXFP4, GGML_PREC_UNDEFINED, true) == (w4a4 ? GGML_PREC_Q4 : GGML_PREC_Q8));
    CHECK(chonk_mmq_prec(GGML_TYPE_MXFP4, GGML_PREC_Q8, true) == GGML_PREC_Q8);
    CHECK(chonk_mmq_prec(GGML_TYPE_MXFP4, GGML_PREC_Q4, true) == GGML_PREC_Q4);
    CHECK(chonk_mmq_prec(GGML_TYPE_MXFP4, GGML_PREC_Q4, false) == GGML_PREC_Q8);
    CHECK(chonk_mmq_prec(GGML_TYPE_NVFP4, GGML_PREC_UNDEFINED, true) == GGML_PREC_Q4);
    CHECK(chonk_mmq_prec(GGML_TYPE_NVFP4, GGML_PREC_Q8, true) == GGML_PREC_Q8);
    CHECK(chonk_mmq_prec(GGML_TYPE_Q4_K, GGML_PREC_UNDEFINED, true) == GGML_PREC_Q8);
    std::printf("PASS %d checks (W4A4=%d)\n", passed, int(w4a4));
}
