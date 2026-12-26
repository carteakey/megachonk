// Tests that parsing a streamed message incrementally gives the same as parsing all of it again for every chunk.
// test-chat does the same with the short outputs of its template tests, here the outputs are long or made to break it.
//
// With --bench [incremental|full] [format], prints the time that the server spends to turn the tokens into diffs.

#include "chat-parity.h"
#include "chat-peg-parser.h"
#include "log.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>

static constexpr llama_token TEXT_TOKEN = 0;

struct test_format {
    std::string              name;
    std::string              tmpl; // file in models/templates, or empty to parse without a template
    std::vector<std::string> specials;
    // pieces of an output of the model, in this order
    std::string              reasoning_end;
    std::string              tool_begin;
    std::string              tool_end;
    bool                     json_args = false; // the file content is a JSON string
};

static const std::string QWEN_TOOL =
    "<tool_call>\n<function=write_file>\n<parameter=path>\nsrc/main.cpp\n</parameter>\n<parameter=content>\n";

static const std::vector<test_format> & formats() {
    static const std::vector<std::string> qwen = { "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>" };
    static const std::vector<test_format> all = {
        { "content-only", "", {}, "\n</think>\n", "<tool_call>", "</tool_call>" },
        { "qwen4", "Qwen4-35B-A3B.jinja", qwen, "</think>", QWEN_TOOL, "\n</parameter>\n</function>\n</tool_call>" },
        { "qwen4-text", "Qwen4-35B-A3B.jinja", {}, "</think>", QWEN_TOOL, "\n</parameter>\n</function>\n</tool_call>" },
        { "qwen3.5", "Qwen3.5-4B.jinja", qwen, "\n</think>\n\n", QWEN_TOOL, "\n</parameter>\n</function>\n</tool_call>" },
        { "deepseek-v3.1", "deepseek-ai-DeepSeek-V3.1.jinja", {}, "</think>",
          "<\xef\xbd\x9ctool\xe2\x96\x81""calls\xe2\x96\x81""begin\xef\xbd\x9c><\xef\xbd\x9ctool\xe2\x96\x81""call\xe2\x96\x81""begin\xef\xbd\x9c>write_file"
          "<\xef\xbd\x9ctool\xe2\x96\x81sep\xef\xbd\x9c>{\"path\": \"src/main.cpp\", \"content\": \"",
          "\"}<\xef\xbd\x9ctool\xe2\x96\x81""call\xe2\x96\x81""end\xef\xbd\x9c><\xef\xbd\x9ctool\xe2\x96\x81""calls\xe2\x96\x81""end\xef\xbd\x9c>", true },
        { "nemochonk", "mistralai-NemoChonk.jinja", { "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]" }, "[/THINK]",
          "[TOOL_CALLS]write_file[ARGS]{\"path\": \"src/main.cpp\", \"content\": \"", "\"}", true },
        { "hermes-json", "NousResearch-Hermes-2-Pro-Llama-3-8B-tool_use.jinja", {}, "\n",
          "<tool_call>\n{\"name\": \"write_file\", \"arguments\": {\"path\": \"src/main.cpp\", \"content\": \"", "\"}}\n</tool_call>", true },
        { "gpt-oss", "openai-gpt-oss-120b.jinja", { "<|start|>", "<|end|>", "<|message|>", "<|channel|>", "<|constrain|>", "<|return|>", "<|call|>" },
          "<|end|><|start|>assistant<|channel|>commentary<|message|>",
          "<|end|><|start|>assistant<|channel|>commentary to=functions.write_file <|constrain|>json<|message|>{\"path\": \"src/main.cpp\", \"content\": \"",
          "\"}", true },
        { "gemma4", "google-gemma-4-31B-it.jinja",
          { "<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|\"|>", "<|think|>" }, "<channel|>",
          "<|tool_call>call:write_file{content:<|\"|>", "<|\"|>,path:<|\"|>src/main.cpp<|\"|>}<tool_call|>" },
        { "minimax-m3", "MiniMax-M3.jinja", {}, "</mm:think>",
          "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"write_file\">]<]minimax[>[<path>src/main.cpp]<]minimax[>[</path>]<]minimax[>[<content>",
          "]<]minimax[>[</content>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>" },
    };
    return all;
}

static std::string reasoning_begin(const test_format & format) {
    if (format.name == "gpt-oss") {
        return "<|channel|>analysis<|message|>";
    }
    if (format.name == "gemma4") {
        return "<|channel>thought\n";
    }
    if (format.name == "nemochonk") {
        return "[THINK]";
    }
    if (format.name == "minimax-m3") {
        return "<mm:think>";
    }
    return "";
}

static common_peg_tokens make_specials(const std::vector<std::string> & pieces) {
    common_peg_tokens specials;
    llama_token       id = TEXT_TOKEN + 1;
    for (const auto & piece : pieces) {
        specials.ids.emplace(piece, id);
        specials.tokens.emplace(id, common_peg_token{ piece, LLAMA_TOKEN_ATTR_CONTROL });
        id++;
    }
    return specials;
}

// Special tokens, and words with the space before them. Without specials there are no token ids
static std::vector<common_chat_input> tokenize(const std::vector<std::string> & specials, const std::string & text) {
    std::vector<common_chat_input> tokens;
    for (size_t pos = 0; pos < text.size();) {
        llama_token id  = TEXT_TOKEN;
        size_t      len = 0;
        for (size_t i = 0; i < specials.size(); i++) {
            if (specials[i].size() > len && text.compare(pos, specials[i].size(), specials[i]) == 0) {
                id  = TEXT_TOKEN + 1 + (llama_token) i;
                len = specials[i].size();
            }
        }
        if (len == 0) {
            len = 1;
            while (pos + len < text.size() && std::isalnum(static_cast<unsigned char>(text[pos + len])) && len < 8) {
                len++;
            }
        }
        common_chat_input token;
        token.append(text.substr(pos, len), specials.empty() ? LLAMA_TOKEN_NULL : id);
        tokens.push_back(std::move(token));
        pos += len;
    }
    return tokens;
}

static common_chat_input join(const std::vector<common_chat_input> & tokens) {
    common_chat_input input;
    for (const auto & token : tokens) {
        input.append(token);
    }
    return input;
}

static common_chat_session make_session(const test_format & format, bool incremental) {
    if (format.tmpl.empty()) {
        return common_chat_session(COMMON_CHAT_FORMAT_CONTENT_ONLY, {}, incremental);
    }

    std::ifstream file("models/templates/" + format.tmpl, std::ios::binary);
    if (!file) {
        throw std::runtime_error("cannot open models/templates/" + format.tmpl + ", run from the root of the repository");
    }
    const std::string source((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    const auto        tmpls = common_chat_templates_init(nullptr, source);
    if (!format.specials.empty()) {
        common_chat_templates_set_specials(tmpls.get(), make_specials(format.specials));
    }

    common_chat_msg user;
    user.role    = "user";
    user.content = "Write a file";

    common_chat_templates_inputs inputs;
    inputs.messages            = { user };
    inputs.reasoning_format    = COMMON_REASONING_FORMAT_AUTO;
    inputs.enable_thinking     = true;
    inputs.parallel_tool_calls = true;
    inputs.tools               = {
        { "write_file", "Write a file", R"({"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]})" },
        { "search", "Search", R"({"type": "object", "properties": {"limit": {"type": "integer"}, "filter": {"type": "object"}, "tags": {"type": "array", "items": {"type": "string"}}}})" },
    };

    common_chat_session_params params;
    params.incremental = incremental;
    if (!format.specials.empty()) {
        params.tokenize = [&format](const std::string & text) { return join(tokenize(format.specials, text)); };
    }
    return common_chat_session(tmpls.get(), nullptr, inputs, params);
}

// English-like text of about n tokens, with some lines, code and characters of several bytes
static std::string make_text(size_t n, uint32_t seed, bool json) {
    static const std::vector<std::string> words = {
        "the", "parser", "keeps", "a", "cursor", "into", "every", "stream", "and", "only", "reads", "new", "bytes", "when", "they", "arrive",
        "from", "model", "which", "is", "much", "faster", "than", "before", "caf\xc3\xa9", "\xe2\x82\xac", "x<y", "int", "return", "value",
    };
    std::mt19937 rng(seed);
    std::string  text;
    for (size_t i = 0; i < n; i += 2) { // the space is a token
        text += words[rng() % words.size()];
        const auto r = rng() % 40;
        if (r == 0) {
            text += json ? ".\\n" : ".\n";
        } else if (r == 1) {
            text += json ? ", \\\"" : ", \"";
        } else {
            text += " ";
        }
    }
    text += "end";
    return text;
}

static std::string make_output(const test_format & format, size_t n_reasoning, size_t n_content, size_t n_tool) {
    std::string output;
    if (n_reasoning > 0) {
        output += reasoning_begin(format) + make_text(n_reasoning, 1, false) + format.reasoning_end;
    } else if (format.name == "gpt-oss") {
        output += n_tool > 0 ? "<|channel|>commentary<|message|>" : "<|channel|>final<|message|>";
    } else if (format.name == "minimax-m3" || format.name == "deepseek-v3.1" || format.name.rfind("qwen", 0) == 0) {
        output += format.reasoning_end; // the generation prompt opens the reasoning
    }
    if (n_content > 0) {
        output += make_text(n_content, 2, false);
    }
    if (n_tool > 0) {
        output += format.tool_begin + make_text(n_tool, 3, format.json_args) + format.tool_end;
    }
    return output;
}

static void test_formats(chat_parity & total) {
    for (const auto & format : formats()) {
        const auto incremental = make_session(format, true);
        const auto full        = make_session(format, false);

        chat_parity parity;
        const auto check = [&](const std::string & output) {
            parity.check(incremental, full, join(tokenize(format.specials, output)), 12);
        };

        for (const auto & [n_reasoning, n_content, n_tool] : std::vector<std::array<size_t, 3>>{
                 { 0, 200, 0 }, { 150, 150, 0 }, { 100, 0, 150 }, { 100, 100, 150 } }) {
            const auto output = make_output(format, n_reasoning, n_content, n_tool);
            check(output);

            // make sure that the streams above are not all rejected or plain text
            auto         session = full;
            const auto & msg     = session.finish(join(tokenize(format.specials, output)));
            const bool   has_reasoning = n_reasoning > 0 && !format.tmpl.empty() && format.name != "hermes-json"; // else it is content
            const bool   has_content   = n_content > 0 || (n_reasoning > 0 && !has_reasoning);
            const size_t n_calls       = n_tool > 0 && !format.tmpl.empty() ? 1 : 0;
            if (msg.reasoning_content.empty() == has_reasoning || msg.content.empty() == has_content || msg.tool_calls.size() != n_calls) {
                throw std::runtime_error(format.name + ": the output does not parse as intended: " + msg.to_json_oaicompat().dump());
            }
        }

        const std::string begin = reasoning_begin(format);
        const std::string end   = format.reasoning_end;

        // the reasoning is never closed
        check(begin + make_text(60, 4, false));
        // only spaces, which are dropped
        check(begin + " \n \n" + end + "  \n answer");
        // tags that are none
        check(begin + "a </thin b </ think> < /think> " + end + "``` \n<think>\nfake\n</think>\n<tool_call>\n```\n<too <tool_cal" + end + "tail");
        check(begin + "`" + end + "` and more\n" + end + "\n\n\n" + end);
        // the tag of a tool call in the text, a call that is cut, and two calls
        check(begin + "x" + end + "y " + format.tool_begin.substr(0, format.tool_begin.size() / 2) + " z");
        check(begin + "x" + end + format.tool_begin + "cut");
        check(begin + "x" + end + format.tool_begin + "one" + format.tool_end + "\n" + format.tool_begin + "two" + format.tool_end);
        // values that look like delimiters or JSON
        check(begin + "x" + end + format.tool_begin + "{\\\"a\\\": [1, {}]}\\n</parameter \\u00e9\\\\" + format.tool_end);
        check(begin + "x" + end + format.tool_begin + "</parameter>\n<parameter=content>\n]<]mini" + format.tool_end + " after");
        // characters of several bytes, whole and broken
        check(begin + "\xf0\x9f\x98\x80\xf0\x9f\x98\x80" + end + "\xe2\x82\xac\xe2\x82" "a\xff\xfe" "b\xf0\x9f\x98" + make_text(20, 5, false) + "\xc3");
        check("");

        printf("%-14s %s\n", format.name.c_str(), parity.summary().c_str());
        if (parity.n_appended == 0) {
            throw std::runtime_error("no chunk took the fast path");
        }
        total.n_outputs  += parity.n_outputs;
        total.n_streams  += parity.n_streams;
        total.n_chunks   += parity.n_chunks;
        total.n_appended += parity.n_appended;
        total.n_errors   += parity.n_errors;
    }
}

// JSON values of every kind, through the arguments of the formats that write JSON or tagged values
static void test_values(chat_parity & total) {
    std::string nested = "1";
    for (int i = 0; i < 70; i++) {
        nested = "[" + nested + "]"; // above the limit of the parser
    }
    std::string list = "[";
    for (int i = 0; i < 60; i++) {
        list += "\"tag" + std::to_string(i) + "\", ";
    }
    list += "\"end\"]";

    const std::vector<std::map<std::string, std::string>> calls = {
        { { "limit", "12345" }, { "filter", R"({"a": {"b": [1, 2.5e3, true, null, "x\"y\u00e9\\"]}, "c": {}})" } },
        { { "tags", list } },
        { { "filter", "{\"deep\": " + nested + "}" } },
        { { "limit", "-1" }, { "tags", "[]" } },
    };
    for (const auto & format : formats()) {
        const bool is_qwen = format.name.rfind("qwen", 0) == 0;
        if (!is_qwen && format.name != "hermes-json" && format.name != "nemochonk") {
            continue;
        }
        const auto incremental = make_session(format, true);
        const auto full        = make_session(format, false);
        for (const auto & call : calls) {
            std::string output = is_qwen ? "x" + format.reasoning_end + "<tool_call>\n<function=search>\n" :
                format.name == "nemochonk" ? "[TOOL_CALLS]search[ARGS]{" : "<tool_call>\n{\"name\": \"search\", \"arguments\": {";
            bool first = true;
            for (const auto & [name, value] : call) {
                output += is_qwen ? "<parameter=" + name + ">\n" + value + "\n</parameter>\n" : (first ? "\"" : ", \"") + name + "\": " + value;
                first = false;
            }
            output += is_qwen ? "</function>\n</tool_call>" : format.name == "nemochonk" ? "}" : "}}\n</tool_call>";
            total.check(incremental, full, join(tokenize(format.specials, output)), 20);
        }
    }
}

// Grammars that use what the templates do not, for every format
static void test_grammars(chat_parity & total) {
    const std::vector<common_peg_arena> parsers = {
        // a lookahead and an atomic parser hide the open text
        build_chat_peg_parser([](common_chat_peg_builder & p) {
            return p.zero_or_more(p.negate(p.literal("END")) + p.content(p.any())) + p.literal("END") + p.reasoning(p.rest()) + p.end();
        }),
        build_chat_peg_parser([](common_chat_peg_builder & p) {
            return p.zero_or_more(p.choice({ p.atomic(p.content(p.literal("[") + p.until("]") + p.literal("]"))), p.reasoning(p.chars("[^\\[]", 1, 5)) })) + p.end();
        }),
        // two alternatives share their start, the first may still fail late
        build_chat_peg_parser([](common_chat_peg_builder & p) {
            const auto text = p.content(p.until("|"));
            return p.choice({ text + p.literal("|A") + p.end(), text + p.literal("|B") + p.reasoning(p.rest()) + p.end() });
        }),
        // more text in the same field after the open one
        build_chat_peg_parser([](common_chat_peg_builder & p) {
            return p.one_or_more(p.content(p.until("|") + p.literal("|") + p.space())) + p.content(p.rest()) + p.end();
        }),
        build_chat_peg_parser([](common_chat_peg_builder & p) {
            return p.tool(p.tool_open(p.literal("<") + p.tool_name(p.until(">")) + p.literal(">")) + p.tool_args(p.json()) + p.optional(p.tool_close(p.literal(";")))) +
                   p.content(p.rest()) + p.end();
        }),
        // the open text is only looked at, and not part of the content yet
        build_chat_peg_parser([](common_chat_peg_builder & p) {
            return p.content(p.until("|") + p.peek(p.literal("|") + p.until(";") + p.literal(";")) + p.until("$")) + p.end();
        }),
        // every word is a call, so a word that is cut must not count as whole
        build_chat_peg_parser([](common_chat_peg_builder & p) {
            return p.zero_or_more(p.space() + p.tool(p.tag(common_chat_peg_builder::TOOL_OPEN, p.tag(common_chat_peg_builder::TOOL_NAME, p.chars("[a-z]", 1, -1))))) + p.rest();
        }),
        // the arguments are not just the JSON text
        build_chat_peg_parser([](common_chat_peg_builder & p) {
            return p.tool(p.tool_open(p.literal("<") + p.tool_name(p.until(">")) + p.literal(">")) +
                          p.tool_args(p.literal("{") + p.tool_arg(p.tool_arg_name(p.until(":")) + p.literal(":") + p.tool_arg_string_value(p.until(";")) + p.literal(";")) +
                                      p.until("}") + p.literal("}"))) + p.end();
        }),
        // the second alternative enters the same brackets one level deeper, which can exceed the recursion limit
        build_chat_peg_parser([](common_chat_peg_builder & p) {
            const auto list = p.rule("list", p.zero_or_more((p.literal("(") + p.ref("list") + p.literal(")")) | p.literal(".")));
            return p.choice({ p.content(p.literal("(") + list + p.literal(")A")), p.content(list + p.literal("B")) }) + p.end();
        }),
    };
    const std::vector<std::string> outputs = {
        "some text before the END and then the reasoning that goes on for a while END",
        "abc[def ghi]jkl [a longer text in brackets that has to be scanned] and the rest [ open",
        "a shared start that is long enough to leave a checkpoint|B and the rest of it",
        "a shared start that is long enough to leave a checkpoint|A",
        "one part of the text that is long enough|  two|\n three parts of the text that is long enough",
        "<run>{\"command\": \"echo a long command that does not end soon\", \"n\": [1, 2, 3, {\"a\": \"b\"}], \"env\": {\"A\": \"1\"}}  ; done",
        "<run>{\"command\": \"echo\"",
        "some content that is long enough for a checkpoint|and a text that follows it; and more $",
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda",
        "<run>{a:b;a long text that belongs to the arguments but is not JSON at all}",
        "(" + std::string(62, '(') + "." + std::string(62, ')') + "........)B",
        "(" + std::string(63, '(') + "." + std::string(63, ')') + "........)B",
        "(" + std::string(63, '(') + "." + std::string(63, ')') + "........)A",
    };
    for (auto format : { COMMON_CHAT_FORMAT_CONTENT_ONLY, COMMON_CHAT_FORMAT_PEG_SIMPLE, COMMON_CHAT_FORMAT_PEG_NATIVE, COMMON_CHAT_FORMAT_PEG_GEMMA4,
                         COMMON_CHAT_FORMAT_PEG_MINIMAX_M3 }) {
        for (const auto & parser : parsers) {
            for (const auto & output : outputs) {
                total.check(common_chat_session(format, parser, true), common_chat_session(format, parser, false), common_chat_input(output), 12);
            }
        }
    }

    // the text of a special token is no delimiter, even when the token arrives in parts
    const std::vector<std::string> specials = { "<x|>", "<y|>" };
    const auto parser = build_chat_peg_parser(make_specials(specials), [](common_chat_peg_builder & p) {
        return p.content(p.until((p.token("<x|>") + p.literal("yes")) | (p.literal("!") + p.token("<y|>")) | p.literal("|"))) + p.reasoning(p.rest()) + p.end();
    });
    for (const std::string output : { "some content that is long enough <x|>no and <x|>no and <x|>yes the rest", "<x|><x|>a content that is long enough <x|>|the rest",
                                     "some content that is long enough <y|>and <y|><y|>more|the rest" }) {
        total.check(common_chat_session(COMMON_CHAT_FORMAT_PEG_NATIVE, parser, true), common_chat_session(COMMON_CHAT_FORMAT_PEG_NATIVE, parser, false),
                    join(tokenize(specials, output)), 12);
    }
}

static uint64_t hash_text(uint64_t hash, const std::string & text) {
    for (unsigned char c : text) {
        hash = (hash ^ c) * 1099511628211ull;
    }
    return (hash ^ 0x100) * 1099511628211ull;
}

static void bench(bool incremental, const std::string & only_format) {
    struct bench_case {
        const char * name;
        std::array<double, 3> parts; // of reasoning, content and tool call
    };
    const std::vector<bench_case> cases = {
        { "prose",                    { 0.0,   1.0,   0.0  } },
        { "reasoning+content",        { 0.5,   0.5,   0.0  } },
        { "reasoning+content+tool",   { 0.375, 0.375, 0.25 } },
    };
    printf("%s parsing\n\n| format | output | tokens | total ms | us/tok | us/tok at the end | diffs |\n|---|---|---:|---:|---:|---:|---|\n", incremental ? "incremental" : "full");
    for (const auto & format : formats()) {
        if (!only_format.empty() && format.name != only_format) {
            continue;
        }
        const auto session = make_session(format, incremental);
        for (const auto & c : cases) {
            if (format.tmpl.empty() && c.parts[1] != 1.0) {
                continue;
            }
            for (size_t n : { 1024, 4096, 8192 }) {
                std::vector<common_chat_input> tokens;
                for (double scale = 1; tokens.size() < n; scale *= 1.01 * n / tokens.size()) {
                    tokens = tokenize(format.specials, make_output(format, size_t(n * scale * c.parts[0]), size_t(n * scale * c.parts[1]), size_t(n * scale * c.parts[2])));
                }
                tokens.resize(n);

                double   best      = 1e300;
                double   best_last = 1e300;
                uint64_t hash      = 0;
                for (int run = 0; run < 3; run++) {
                    task_result_state state(session);
                    state.generated_tool_call_ids = { "id" };
                    hash = 14695981039346656037ull;

                    double total = 0;
                    double last  = 0;
                    for (size_t i = 0; i < tokens.size(); i++) {
                        std::vector<common_chat_msg_diff> diffs;
                        const auto t0 = std::chrono::steady_clock::now();
                        state.update_chat_msg(tokens[i], true, diffs);
                        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                        total += us;
                        last  += i + 100 >= tokens.size() ? us : 0;
                        for (const auto & d : diffs) {
                            hash = hash_text(hash, d.reasoning_content_delta);
                            hash = hash_text(hash, d.content_delta);
                            hash = hash_text(hash, std::to_string(d.tool_call_index) + d.tool_call_delta.id + d.tool_call_delta.name);
                            hash = hash_text(hash, d.tool_call_delta.arguments);
                        }
                    }
                    best      = std::min(best, total);
                    best_last = std::min(best_last, last / 100);
                }
                printf("| %s | %s | %zu | %.2f | %.2f | %.2f | %016llx |\n", format.name.c_str(), c.name, tokens.size(), best / 1000, best / tokens.size(),
                       best_last, (unsigned long long) hash);
                fflush(stdout);
            }
        }
    }
}

int main(int argc, char ** argv) {
    if (argc > 1 && strcmp(argv[1], "--bench") == 0) {
        bench(argc < 3 || strcmp(argv[2], "full") != 0, argc < 4 ? "" : argv[3]);
        return 0;
    }
    // rejected outputs are logged as warnings
    common_log_set_verbosity_thold(LOG_LEVEL_ERROR);
    try {
        chat_parity total;
        test_formats(total);
        test_values(total);
        test_grammars(total);
        printf("all: %s\n", total.summary().c_str());
    } catch (const std::exception & e) {
        fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
    return 0;
}
