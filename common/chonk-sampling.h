#pragma once

#include "sampling.h"

// v2_c3: true when the CPU chain can only ever return argmax(logits + bias): no grammar, no reasoning
// budget, an optional logit bias first, every other sampler keeps the top token and the last is greedy.
// *logit_bias gets that bias sampler (or nullptr). Such a request may run on a token-only backend
// argmax (llama_attach_target_argmax).
bool common_sampler_is_argmax(const struct common_sampler * gsmpl, const struct llama_sampler ** logit_bias = nullptr);
