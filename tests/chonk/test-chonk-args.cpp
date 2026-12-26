// The chonk arguments of common/arg.cpp against their environment variables.

#include "arg.h"
#include "common.h"
#include "speculative.h"

#include <cstdio>
#include <string>
#include <vector>

#undef NDEBUG
#include <cassert>

static bool parse(std::vector<std::string> args, common_params & params, llama_example ex = LLAMA_EXAMPLE_SERVER) {
    std::vector<char *> argv;
    for (auto & arg : args) {
        argv.push_back(arg.data());
    }
    return common_params_parse((int) argv.size(), argv.data(), params, ex);
}

int main() {
    printf("test-chonk-args: test --chonk-multi-slot against LLAMA_CHONK_MULTI_SLOT\n");
    {
        const std::string saved = common_get_env("LLAMA_CHONK_MULTI_SLOT");

        common_set_env("LLAMA_CHONK_MULTI_SLOT", "0");
        common_params p_env;
        assert(parse({ "binary_name", "-m", "model.gguf" }, p_env));
        assert(p_env.chonk_multi_slot == false);

        // the argument wins over the variable
        common_params p_arg;
        assert(parse({ "binary_name", "-m", "model.gguf", "--chonk-multi-slot" }, p_arg));
        assert(p_arg.chonk_multi_slot == true);

        common_set_env("LLAMA_CHONK_MULTI_SLOT", saved);
    }

    printf("test-chonk-args: test common_speculative_draft_dflash2_geometry\n");
    {
        auto g = common_speculative_draft_dflash2_geometry(false, 5, 16, 100, 10);
        assert(g.n_block_tokens == 6);
        assert(g.n_verify_tokens == 5);
        assert(g.fits);

        g = common_speculative_draft_dflash2_geometry(true, 5, 16, 100, 116);
        assert(g.n_block_tokens == 16);
        assert(g.n_verify_tokens == 5);
        assert(g.fits);

        g = common_speculative_draft_dflash2_geometry(true, 5, 16, 100, 115);
        assert(g.n_block_tokens == 16);
        assert(g.n_verify_tokens == 5);
        assert(!g.fits);

        g = common_speculative_draft_dflash2_geometry(true, 20, 16, 0, 16);
        assert(g.n_block_tokens == 16);
        assert(g.n_verify_tokens == 15);
        assert(g.fits);

        g = common_speculative_draft_dflash2_geometry(true, 0, 16, 0, 16);
        assert(g.n_block_tokens == 16);
        assert(g.n_verify_tokens == 0);
        assert(g.fits);

        g = common_speculative_draft_dflash2_geometry(true, 5, 0, 0, 16);
        assert(g.n_block_tokens == 0);
        assert(g.n_verify_tokens == 0);
        assert(!g.fits);
    }

    printf("test-chonk-args: test --[no-]spec-draft-full-block against LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK\n");
    {
        const std::string saved = common_get_env("LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK");

        common_set_env("LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK", "");
        common_params p_default;
        assert(p_default.speculative.draft.full_block == false);
        assert(parse({ "binary_name", "-m", "model.gguf" }, p_default, LLAMA_EXAMPLE_SPECULATIVE));
        assert(p_default.speculative.draft.full_block == false);

        common_params p_on;
        assert(parse({ "binary_name", "-m", "model.gguf", "--spec-draft-full-block" }, p_on, LLAMA_EXAMPLE_SPECULATIVE));
        assert(p_on.speculative.draft.full_block == true);

        common_params p_off;
        assert(parse({ "binary_name", "-m", "model.gguf", "--spec-draft-full-block", "--no-spec-draft-full-block" }, p_off, LLAMA_EXAMPLE_SPECULATIVE));
        assert(p_off.speculative.draft.full_block == false);

        common_set_env("LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK", "1");
        common_params p_env_on;
        assert(parse({ "binary_name", "-m", "model.gguf" }, p_env_on, LLAMA_EXAMPLE_SPECULATIVE));
        assert(p_env_on.speculative.draft.full_block == true);

        common_params p_env_override_off;
        assert(parse({ "binary_name", "-m", "model.gguf", "--no-spec-draft-full-block" }, p_env_override_off, LLAMA_EXAMPLE_SERVER));
        assert(p_env_override_off.speculative.draft.full_block == false);

        common_set_env("LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK", "0");
        common_params p_env_off;
        assert(parse({ "binary_name", "-m", "model.gguf" }, p_env_off, LLAMA_EXAMPLE_SERVER));
        assert(p_env_off.speculative.draft.full_block == false);

        common_params p_env_override_on;
        assert(parse({ "binary_name", "-m", "model.gguf", "--spec-draft-full-block" }, p_env_override_on, LLAMA_EXAMPLE_SERVER));
        assert(p_env_override_on.speculative.draft.full_block == true);

        common_set_env("LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK", saved);
    }

    printf("test-chonk-args: all tests OK\n");
    return 0;
}
