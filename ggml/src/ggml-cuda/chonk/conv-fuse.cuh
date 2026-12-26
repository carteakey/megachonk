#pragma once

#include "../common-context.cuh"

// [TAG_CHONK_MEGAFUSE] rollback-slot conv1d+silu (matches llama-graph.cpp build_conv_state_store with n_rs_seq > 0)
// Writes overlapping sliding windows of size d_conv-1 into slot Kw-1-w (slot 0 newest).
struct ggml_cuda_ssm_conv_state_rs {
    const float * state;      // [d_conv - 1, channels, n_seqs]
    int64_t       state_sc;
    int64_t       state_sj;
    int64_t       state_ss;
    const float * x;          // [channels, n_t, n_seqs]
    int64_t       x_st;
    int64_t       x_ss;
    float       * store;      // slot 0 base in conv_states_all
    int64_t       store_sc;
    int64_t       store_sj;
    int64_t       store_ss;
    int64_t       store_slot; // stride between rollback slots in floats
    int64_t       Kw;         // min(n_t, n_rs_seq + 1)
};

void ggml_cuda_op_ssm_conv_state_rs(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_ssm_conv_state_rs & args,
        const ggml_tensor * conv_w,
        ggml_tensor * silu_dst);
