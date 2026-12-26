#pragma once

#include "../llama-memory.h"

namespace chonk {

struct memory_params : llama_memory_params {
    ggml_type type_k_idx  = GGML_TYPE_COUNT; // QSA indexer keys (qwen4exp only), GGML_TYPE_COUNT = auto
    bool      image_input = false;           // image (M-RoPE) input is possible
};

}
