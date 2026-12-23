#include "common-context.cuh"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_cuda_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)

    // rs_replay: the cpys of the k, v, g, beta inputs into the pending rows, null when not fused
    float * in_dst[4] = {};
    int64_t in_nb2[4] = {}; // token stride in elements
    int64_t in_nb3[4] = {}; // seq stride in elements
};

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_cuda_try_gdn_cache_fusion)
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache);

// the inputs that the kernel computes itself: q and k as rms_norm + scale of the raw rows, beta as the sigmoid of
// the logits, the gate as softplus(alpha + dt)*a. alpha has the strides of beta
struct ggml_cuda_gated_delta_net_prologue {
    const float * q;
    const float * k;
    int64_t       sq1, sq2, sq3; // head, token and seq strides of q and k in elements
    float         eps;           // of the rms_norm
    float         qk_scale;      // of the scale after it
    const float * beta;
    int64_t       sb1, sb2, sb3;
    const float * alpha;
    const float * dt;            // [H]
    const float * a;             // [H]
};

// whether dst with these fused stores runs the kernel that takes the tokens one by one, the only one with a prologue
bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache);

// the gdn with the fused stores and the prologue (see ggml_cuda_try_fuse_gdn_prologue)
void ggml_cuda_op_gated_delta_net_prologue(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                           ggml_cuda_gated_delta_net_fused_cache cache,
                                           ggml_cuda_gated_delta_net_prologue pro);

void ggml_cuda_gdp_restore_layers(int layers, ggml_tensor ** r, ggml_tensor ** s,
        ggml_tensor ** history, ggml_tensor ** log, int plane, int first, int end);

// ggml_gated_delta_product: S_k = 128, R = 3, F32 or BF16 q/k/v (see gated_delta_product_cuda)
bool ggml_cuda_gdp_mma_supported(int device, const ggml_tensor * dst);
bool ggml_cuda_gated_delta_product_supported(const ggml_tensor * op);
void ggml_cuda_op_gated_delta_product(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// [TAG_CHONK_MEGAFUSE] fused cache output & optional prologue for ggml_gated_delta_product
struct ggml_cuda_gated_delta_product_fused_cache {
    float * data    = nullptr; // rollback slot 0 base in state cache
    int64_t ss_head = 0;       // head stride in floats (d*cols)
    int64_t ss_seq  = 0;       // seq stride in floats
    int64_t ss_slot = 0;       // rollback slot stride in floats
};

struct ggml_cuda_gated_delta_product_prologue {
    const float * q_raw    = nullptr; // raw conv-silu q [S_k, H, 1, t*s] (nemochonk.cpp:422)
    const float * k_raw    = nullptr; // raw conv-silu k [S_k, H, R, t*s] (nemochonk.cpp:423)
    int64_t       sq_head = 0, sq_tok = 0;
    int64_t       sk_head = 0, sk_step = 0, sk_tok = 0;
    float         eps_rms  = 0.0f;    // eps / S_k (matches build_gdn_l2_norm)
    float         qk_scale = 0.0f;    // 1 / sqrt(S_k)
    const float * beta_raw = nullptr; // [H*R, t*s] (nemochonk.cpp:425)
    int64_t       sb_step = 0, sb_tok = 0;
    const float * alpha    = nullptr; // [H, t*s] (nemochonk.cpp:426)
    int64_t       sa_tok = 0;
    const float * dt       = nullptr; // [H]
    const float * a        = nullptr; // [H]
    bool          has_clamp = false;
    float         decay_min = 0.0f;
};

void ggml_cuda_op_gated_delta_product_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        ggml_cuda_gated_delta_product_fused_cache cache);

void ggml_cuda_op_gated_delta_product_prologue(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        ggml_cuda_gated_delta_product_fused_cache cache,
        ggml_cuda_gated_delta_product_prologue pro);
