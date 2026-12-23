#include "parsers.h"

#include "log.h"

// Mistral NemoChonk: [MODEL_SETTINGS] carries reasoning_effort and json_schema, the answer is bare JSON,
// tool calls are [TOOL_CALLS]name[ARGS]{...}. Follows mistral_common (tokenizer v15) where it has an equivalent.

static const char * const NEMOCHONK_NO_THINK = "[THINK][/THINK]";

common_chat_params common_chat_params_init_nemochonk(const common_chat_template &    tmpl,
                                                     const autoparser::generation_params & inputs) {
    common_chat_params data;

    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = inputs.json_schema.is_object() && !inputs.json_schema.empty();
    auto extract_reasoning   = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;
    auto allow_tool_calls    = has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;

    auto params = inputs;
    if (!params.extra_context.is_object()) {
        params.extra_context = json::object();
    }

    // mistral_common only accepts low, high and max. These aliases and "none" are our own choice.
    std::string effort;
    if (params.extra_context.contains("reasoning_effort") && params.extra_context.at("reasoning_effort").is_string()) {
        effort = params.extra_context.at("reasoning_effort").get<std::string>();
        if (effort == "minimal") {
            effort = "low";
        } else if (effort == "medium") {
            effort = "high";
        } else if (effort == "xhigh") {
            effort = "max";
        } else if (effort == "off") {
            effort = "none";
        }
        params.extra_context["reasoning_effort"] = effort;
    }
    const bool thinking_off = !inputs.enable_thinking || effort == "none";
    if (thinking_off) {
        // [MODEL_SETTINGS] needs a level
        params.extra_context["reasoning_effort"] = "low";
    }

    if (has_response_format) {
        params.extra_context["json_schema"] = inputs.json_schema;
    }

    if (has_tools && tmpl.source().find("[AVAILABLE_TOOLS]") == std::string::npos) {
        LOG_WRN("NemoChonk chat template does not render tools, the model will not see them; use --chat-template-file\n");
    }

    data.supports_thinking  = true;
    data.thinking_start_tag = "[THINK]";
    data.thinking_end_tags  = {"[/THINK]", "[TOOL_CALLS]"};
    data.prompt             = common_chat_template_direct_apply_impl(tmpl, params);
    data.generation_prompt  = common_chat_template_generation_prompt_impl(tmpl, params);
    data.format             = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.preserved_tokens   = {
        "[THINK]",
        "[/THINK]",
        "[TOOL_CALLS]",
        "[ARGS]",
    };

    // lets llama-server save a checkpoint right before a user message (llama.cpp#35511)
    data.message_delimiters = {
        { COMMON_CHAT_ROLE_USER, "[INST]" },
    };

    // the template embedded in the GGUF cannot turn thinking off, close an empty block for it
    if (thinking_off && inputs.add_generation_prompt && !string_ends_with(data.prompt.str(), NEMOCHONK_NO_THINK)) {
        data.prompt.append(NEMOCHONK_NO_THINK);
        data.generation_prompt = NEMOCHONK_NO_THINK;
    }

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        data.generation_prompt.clear();
        if (!msg.reasoning_content.empty() || inputs.continue_final_message == COMMON_CHAT_CONTINUATION_REASONING) {
            data.generation_prompt = "[THINK]" + msg.reasoning_content;
        }
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            if (!msg.reasoning_content.empty()) {
                data.generation_prompt += "[/THINK]";
            }
            data.generation_prompt += msg.render_content();
        }

        data.prompt.append(data.generation_prompt);
    }

    auto include_grammar = true;

    data.parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto generation_prompt = p.eps();

        auto reasoning = p.eps();
        if (extract_reasoning) {
            // a repeated [THINK] inside the reasoning is dropped
            auto text = p.reasoning(p.until_one_of({"[THINK]", "[/THINK]", "[TOOL_CALLS]"}));
            auto close = p.choice({p.literal("[/THINK]"), p.peek(p.literal("[TOOL_CALLS]"))});
            // GBNF has no lookahead, the peek would let the answer (a schema, or no tool call) start unclosed
            if (has_response_format || (has_tools && !allow_tool_calls)) {
                close = p.gbnf(close, "\"[/THINK]\"");
            }
            reasoning = p.optional("[THINK]" + text + p.zero_or_more("[THINK]" + text) + close);
        }

        // content up to a tool call, dropping a stray [/THINK] and whitespace that only precedes the call
        auto content_before_tool_calls = [&]() {
            std::vector<std::string> stops = {"[TOOL_CALLS]"};
            if (extract_reasoning) {
                stops.push_back("[/THINK]");
            }
            auto text = p.content(p.until_one_of(stops));
            auto body = extract_reasoning ? text + p.zero_or_more("[/THINK]" + text) : text;
            return p.choice({p.space() + p.peek(p.literal("[TOOL_CALLS]")), body});
        };

        auto tool_calls = [&](int min_calls) {
            auto tool_choice = p.choice();
            foreach_function(inputs.tools, [&](size_t tool_index, const json & tool) {
                const auto & function = tool.at("function");
                std::string  name     = function.at("name");
                const auto   schema   = common_chat_tool_parameters(function);
                const auto   id       = "tool-" + std::to_string(tool_index);

                // unconstrained output may drop [ARGS] before "{", the grammar still requires it
                auto separator = p.gbnf(p.choice({p.literal("[ARGS]"), p.peek(p.literal("{"))}), "\"[ARGS]\"");

                tool_choice |= p.rule(id, p.tool_open(p.tool_name(p.literal(name)) + separator) +
                                              p.tool_args(p.schema(p.json(), id + "-schema", schema)));
            });

            // text after the arguments is discarded, the grammar allows none
            auto trailing  = p.gbnf(p.until("[TOOL_CALLS]"), "\"\"");
            auto max_calls = inputs.parallel_tool_calls ? -1 : 1;
            return p.trigger_rule("tool-call", p.repeat("[TOOL_CALLS]" + tool_choice + trailing, min_calls, max_calls));
        };

        if (has_response_format) {
            auto answer = p.content(p.schema(p.json(), "response-format", inputs.json_schema));
            if (!allow_tool_calls) {
                return generation_prompt + (reasoning << answer);
            }
            auto calls = p.space() + tool_calls(1);
            if (inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED) {
                return generation_prompt + reasoning + calls;
            }
            return generation_prompt + (reasoning << p.choice({calls, answer}));
        }

        if (allow_tool_calls) {
            auto min_calls = inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED ? 1 : 0;
            return generation_prompt + reasoning + content_before_tool_calls() + tool_calls(min_calls);
        }

        if (has_tools) {
            // tool_choice "none": the grammar forbids [TOOL_CALLS], without it a call is discarded
            return generation_prompt + reasoning + content_before_tool_calls() +
                   p.gbnf(p.optional("[TOOL_CALLS]" + p.rest()), "\"\"");
        }

        include_grammar = false;
        if (!extract_reasoning) {
            return generation_prompt + p.content(p.rest());
        }
        auto text = p.content(p.until("[/THINK]"));
        return generation_prompt + reasoning + text + p.zero_or_more("[/THINK]" + text);
    });

    // a user grammar (only possible without tool calls) must not be replaced
    if (include_grammar && (allow_tool_calls || has_response_format || inputs.grammar.empty())) {
        data.grammar_lazy = !has_response_format && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_AUTO;

        data.grammar = build_grammar([&](const common_grammar_builder & builder) {
            data.parser.build_grammar(builder, data.grammar_lazy);
        });

        // turned into a token trigger by common_sampling_add_grammar_triggers
        data.grammar_triggers = {
            { COMMON_GRAMMAR_TRIGGER_TYPE_WORD, "[TOOL_CALLS]" }
        };
    }

    return data;
}
