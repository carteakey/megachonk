#pragma once

#include "fit.h"

// the main model of a draft whose context needs one as its ctx_other to be created: a draft that borrows the embeddings,
// the output matrix or the KV cache of its target (Gemma4Assistant, EAGLE3, DFlash without its own token_embd/output)
struct common_fit_target {
    const std::vector<std::string> & paths_model;
    const llama_model_params       & mparams;
    const llama_context_params     & cparams;
};

// what to reserve for a draft model that cannot be measured
//   - draft_file_bytes: the size of all the splits of the model, files that do not exist count as 0
//   - draft_uses_device: whether the model may put layers on dev, false for a model that is kept in the CPU or on other devices
//   - draft_reserve: the reservation per device of devs. How the layers would be split is not known, so each device that the
//     draft may use reserves all of them. This covers the weights only, the context and the compute buffers do not have a size yet
size_t common_fit_draft_file_bytes(const std::vector<std::string> & paths_model);
bool   common_fit_draft_uses_device(const llama_model_params & mparams, ggml_backend_dev_t dev);
std::vector<size_t> common_fit_draft_reserve(
     const std::vector<std::string> & paths_model,
           const llama_model_params & mparams,
    const std::vector<ggml_backend_dev_t> & devs);

// common_get_device_memory_data of fit.h with a target for a draft model whose context cannot be created without a
// ctx_other. nullptr if there is none
common_device_memory_data_vec common_get_device_memory_data(
     const std::vector<std::string> & paths_model,
           const llama_model_params * mparams,
         const llama_context_params * cparams,
    std::vector<ggml_backend_dev_t> & devs,
                           uint32_t & hp_ngl,
                           uint32_t & hp_ngl_skip,
                           uint32_t & hp_n_ctx_train,
                           uint32_t & hp_n_expert,
                     ggml_log_level   log_level,
            const common_fit_target * target);
