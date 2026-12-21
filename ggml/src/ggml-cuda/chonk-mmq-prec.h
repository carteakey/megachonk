#pragma once

#include "ggml.h"
#include <cstdlib>
#include <cstring>

// Keep MXFP4 on Q8_1 across verify widths unless Q4 was explicitly requested.
inline ggml_prec chonk_mmq_prec(ggml_type type, ggml_prec prec, bool blackwell) {
    if (!blackwell || prec == GGML_PREC_Q8) {
        return GGML_PREC_Q8;
    }
    if (type == GGML_TYPE_MXFP4) {
        static const bool w4a4 = [] {
            const char * flag = std::getenv("CHONK_SM120_MXFP4_W4A4");
            return flag && std::strcmp(flag, "1") == 0;
        }();
        return prec == GGML_PREC_Q4 || w4a4 ? GGML_PREC_Q4 : GGML_PREC_Q8;
    }
    return type == GGML_TYPE_NVFP4 ? GGML_PREC_Q4 : GGML_PREC_Q8;
}
