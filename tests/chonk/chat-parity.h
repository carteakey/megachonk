#pragma once

// Feeds the same output to a session that reuses its work between chunks, and to one that parses the whole output again
// for every chunk. Both must give the same message, the same diffs and the same errors after every chunk.

#include "chat.h"
#include "server-task.h"

#include <algorithm>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

struct chat_parity {
    size_t n_outputs  = 0;
    size_t n_streams  = 0;
    size_t n_chunks   = 0;
    size_t n_appended = 0; // chunks that were only scanned, not parsed again
    size_t n_errors   = 0; // chunks that both sessions rejected

    // The sessions must be new, created with incremental set and not set
    void check(const common_chat_session & incremental, const common_chat_session & full, const common_chat_input & output, size_t n_mutations = 3) {
        std::seed_seq seed(output.text.begin(), output.text.end());
        std::mt19937  rng(seed);

        n_outputs++;
        for (size_t size : { 1, 3, 7 }) {
            check_stream(incremental, full, split(output, [&] { return size; }), false, rng);
        }
        check_stream(incremental, full, split_tokens(output), false, rng);
        check_stream(incremental, full, split_tokens(output), true, rng);
        check_stream(incremental, full, split(output, [&] { return rng() % 24; }), false, rng); // some are empty
        check_stream(incremental, full, split(output, [&] { return 1 + rng() % 6; }), true, rng);

        for (size_t i = 0; i < n_mutations; i++) {
            const auto mutated = mutate(output, rng);
            n_outputs++;
            check_stream(incremental, full, split(mutated, [&] { return 1 + rng() % 9; }), i % 2 == 1, rng);
        }
    }

    std::string summary() const {
        return std::to_string(n_outputs) + " outputs, " + std::to_string(n_streams) + " streams, " + std::to_string(n_chunks) + " chunks (" +
               std::to_string(n_appended) + " appended, " + std::to_string(n_errors) + " rejected)";
    }

  private:
    static std::vector<common_chat_input> split(const common_chat_input & output, const std::function<size_t()> & next_size) {
        std::vector<common_chat_input> chunks;
        for (size_t pos = 0; pos < output.size();) {
            const size_t n = std::min(next_size(), output.size() - pos);
            chunks.push_back(output.substr(pos, n));
            pos += n;
        }
        return chunks;
    }

    // One chunk per token, or per run of up to 5 bytes when the output has no tokens
    static std::vector<common_chat_input> split_tokens(const common_chat_input & output) {
        std::vector<common_chat_input> chunks;
        for (size_t pos = 0; pos < output.size();) {
            size_t end = pos + 1;
            while (end < output.size() && output.tokens[end] == LLAMA_TOKEN_NULL && (output.tokens[pos] != LLAMA_TOKEN_NULL || end < pos + 5)) {
                end++;
            }
            chunks.push_back(output.substr(pos, end - pos));
            pos = end;
        }
        return chunks;
    }

    // Break the output in up to 3 places
    static common_chat_input mutate(const common_chat_input & output, std::mt19937 & rng) {
        static const std::vector<std::string> pieces = {
            "\xff", "\xe2\x82", "\xf0\x9f\x98\x80", "\xc3\xa9", "\xed\xa0\x80", "<", "</", "\"", "\\", "\\u12", "{", "}", "[", ",", "\n", "\n\n", " ",
            "<think>", "</think>", "```\n<think>\nfake\n</think>\n```", "<tool_call>", "</tool_call>", "\n</parameter>\n", "</function>",
        };
        common_chat_input out = output;
        for (size_t n = 1 + rng() % 3; n > 0; n--) {
            const size_t pos  = rng() % (out.size() + 1);
            const size_t len  = std::min<size_t>(rng() % 16, out.size() - pos);
            auto         head = out.substr(0, pos);
            const auto   cut  = out.substr(pos, len);
            const auto   tail = out.substr(pos + len);
            switch (rng() % 4) {
                case 0: // drop
                    break;
                case 1: // repeat
                    head.append(cut);
                    head.append(cut);
                    break;
                default:
                    head.append(pieces[rng() % pieces.size()], 0);
                    head.append(cut);
                    break;
            }
            head.append(tail);
            out = std::move(head);
        }
        return out;
    }

    static void require(bool ok, const char * what, const std::string & fed) {
        if (!ok) {
            throw std::runtime_error(std::string("incremental parsing differs in ") + what + " after: " + fed);
        }
    }

    static bool same_msg(const common_chat_msg & a, const common_chat_msg & b) { return a == b && a.extra_json == b.extra_json; }

    static bool same_diffs(const std::vector<common_chat_msg_diff> & a, const std::vector<common_chat_msg_diff> & b) {
        return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const common_chat_msg_diff & x, const common_chat_msg_diff & y) {
            return x == y && x.reasoning_content_delta == y.reasoning_content_delta; // operator== leaves out the reasoning
        });
    }

    void check_stream(const common_chat_session & incremental, const common_chat_session & full, const std::vector<common_chat_input> & chunks,
                      bool filter_tool_calls, std::mt19937 & rng) {
        task_result_state a(incremental);
        task_result_state b(full);
        for (int i = 0; i < 32; i++) {
            // the server draws random IDs otherwise
            a.generated_tool_call_ids.push_back("id" + std::to_string(i));
        }
        b.generated_tool_call_ids = a.generated_tool_call_ids;

        const auto update = [&](task_result_state & state, const common_chat_input & chunk, bool is_partial, std::vector<common_chat_msg_diff> & diffs) {
            try {
                state.update_chat_msg(chunk, is_partial, diffs, filter_tool_calls);
            } catch (const std::exception & e) {
                return "error: " + std::string(e.what());
            }
            return std::string();
        };

        // half of the streams go on with a copy of the session at some point
        const size_t i_copy = rng() % (2 * chunks.size() + 1);

        n_streams++;
        std::string fed;
        for (size_t i = 0; i <= chunks.size(); i++) {
            const bool is_partial = i < chunks.size();
            const auto chunk      = is_partial ? chunks[i] : common_chat_input();
            if (i == i_copy) {
                const common_chat_session copy = a.chat_session;
                a.chat_session = copy;
            }
            fed += chunk.text;

            std::vector<common_chat_msg_diff> diffs_a;
            std::vector<common_chat_msg_diff> diffs_b;
            const auto error_a = update(a, chunk, is_partial, diffs_a);
            const auto error_b = update(b, chunk, is_partial, diffs_b);

            n_chunks++;
            n_errors   += !error_b.empty();
            n_appended += a.chat_session.appended().has_value();
            require(!b.chat_session.appended(),                           "the reference",     fed);
            require(error_a == error_b,                                   "the error",         fed);
            require(same_msg(a.chat_session.msg(), b.chat_session.msg()), "the message",       fed);
            require(same_msg(a.chat_msg, b.chat_msg),                     "the server message", fed);
            require(same_diffs(diffs_a, diffs_b),                         "the diffs",         fed);
        }
    }
};
