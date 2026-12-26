// Single-query GQA 16 case with 256-dim heads, CUDA only. Not in template-instances, which generate_cu_files.py owns.
#include "../fattn-mma-f16.cuh"

DECL_FATTN_MMA_F16_CASE(256, 256, 1, 16, GGML_TYPE_F16, GGML_TYPE_F16);
