#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <vector>

struct llama_ubatch;

// Opt-in trace of the QSA block selection, the input of scripts/hidraft_replay.py.
// CHONK_QSA_TRACE_OUT=<path> appends to <path>. Unset: no graph node, no copy, one flag test per graph and ubatch.
//
// The file is a sequence of little-endian records:
//   u32 magic "QSAT", u32 version, u32 kind, u32 payload bytes, payload
//   kind 0, one per ubatch: u32 n_tokens, i32 pos[n_tokens], i32 seq[n_tokens], i32 token[n_tokens] (-1: embedding)
//   kind 1, one per QSA layer, after the ubatch's kind 0:
//           u32 il, u32 kpool, u32 i_first, u32 n_rows, u32 n_top, i32 block[n_rows][n_top], f32 score[n_rows][n_top]
//           row r belongs to ubatch token i_first + r, a block is kpool consecutive tokens, -inf marks an unused entry
// Block numbers count from the start of the sequence, so only single sequence contexts are traced.

struct llama_qsa_trace_layer {
    int32_t       il;
    uint32_t      kpool;
    ggml_tensor * top_k; // I32 [n_top, n_tokens]
    ggml_tensor * score; // F32 [1, n_top, n_tokens]
};

// a larger ubatch is prompt processing: only its last token selects for a draft
constexpr uint32_t LLAMA_QSA_TRACE_MAX_ROWS = 64;

bool llama_qsa_trace_enabled();

// the tensors must be computed
void llama_qsa_trace_write(const llama_ubatch & ubatch, const std::vector<llama_qsa_trace_layer> & layers);
