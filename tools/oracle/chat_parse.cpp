// The oracle's reply parse: what llama-server's chat code at the pin
// (common/chat.cpp, common_chat_session) makes of a model's output, with
// no model loaded.
//
//   chat_parse <template> <bos> <eos> < cases.json > replies.json
//
// cases.json is {"tools": [...], "cases": [{"name", "output", and
// optionally "tools": false, "tool_choice", "parallel_tool_calls",
// "reasoning_format"}]}. Each case is read the two ways the server reads
// a reply: `whole` is the parse of the finished text (finish()), and
// `streamed` is the sum of the deltas a client gets when the text
// arrives one character at a time (feed(), then finish(), through
// common_chat_msg_diff::compute_diffs as tools/server/server-task.cpp
// does). `error` beside either is what the server answers with instead:
// a stream whose finished parse has fewer calls than it already sent
// throws there.
//
//   chat_parse --grammars <template> <bos> <eos> < requests.json > grammars.json
//
// requests.json is {"tools": [...], "requests": [{"name", and optionally
// "tools": [...], "tool_choice", "parallel_tool_calls", and an "assistant"
// message to continue, in the mode "continue_final_message"}]}. Each request,
// under tool_choice "auto" where it names none, gives the grammar
// llama-server would sample with: `lazy`, its `triggers` and its GBNF
// text, or the `error` the request is refused with. One that is not lazy
// has the `prompt` as well, the text of the generation prompt that
// common/sampling.cpp feeds it before the first draw. An absent "parallel_tool_calls" takes the template's
// own default, as tools/server/server-common.cpp does.
//
//   chat_parse --cuts <template> <bos> <eos> < cuts.json > rows.json
//
// cuts.json's cases name their "template". Those of this one are read as
// if the reply had ended after each of its characters, one row a cut:
// [bytes, reasoning, content, name, arguments, name, ...], or [bytes]
// where the server would answer with an error. It is the streamed
// reading; a cut the finished parse reads otherwise has a second row,
// which starts with "whole".
//
// llama.cpp logs to stdout, so stdout is pointed at stderr until the
// answer is written.
#include "chat.h"
#include "common.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <unistd.h>

static common_json message(const common_chat_msg & msg) {
    common_json out   = common_json::object();
    out["reasoning"]  = msg.reasoning_content;
    out["content"]    = msg.content;
    common_json calls = common_json::array();
    for (const auto & call : msg.tool_calls) {
        common_json one   = common_json::object();
        one["name"]       = call.name;
        one["arguments"]  = call.arguments;
        calls.push_back(one);
    }
    out["calls"] = calls;
    return out;
}

// One reply as a row: where it was cut, the thought, the text, and each
// call's name and arguments; the cut alone where it is refused.
static common_json row_of(size_t at, const common_chat_msg * msg) {
    common_json row = common_json::array();
    row.push_back(at);
    if (msg != nullptr) {
        row.push_back(msg->reasoning_content);
        row.push_back(msg->content);
        for (const auto & call : msg->tool_calls) {
            row.push_back(call.name);
            row.push_back(call.arguments);
        }
    }
    return row;
}

// The first line of what was thrown: the rest quotes the message.
static common_json failure(const std::exception & e) {
    const std::string what  = e.what();
    common_json       error = common_json::object();
    error["error"]          = what.substr(0, what.find('\n'));
    return error;
}

static size_t char_len(unsigned char lead) {
    return lead < 0x80 ? 1 : lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
}

static common_chat_templates_inputs one_turn() {
    common_json user     = common_json::object();
    user["role"]         = "user";
    user["content"]      = "Hi";
    common_json messages = common_json::array();
    messages.push_back(user);
    common_chat_templates_inputs inputs;
    inputs.messages              = common_chat_msgs_parse_oaicompat(messages);
    inputs.add_generation_prompt = true;
    inputs.enable_thinking       = true;
    return inputs;
}

static common_json grammar_of(const common_chat_templates * tmpls, const common_json & spec, const common_json & request) {
    common_json out = common_json::object();
    try {
        auto inputs                = one_turn();
        inputs.tools               = common_chat_tools_parse_oaicompat(request.value("tools", spec.at("tools")));
        inputs.tool_choice         = common_chat_tool_choice_parse_oaicompat(
            request.value("tool_choice", common_json("auto")), inputs.tools);
        if (request.contains("assistant")) {
            auto message    = request.at("assistant");
            message["role"] = "assistant";
            auto messages   = common_json::array();
            messages.push_back(message);
            inputs.messages.push_back(common_chat_msgs_parse_oaicompat(messages).back());
            inputs.add_generation_prompt  = false;
            inputs.continue_final_message = common_chat_continuation_parse(
                request.value("continue_final_message", common_json(true)));
        }
        inputs.reasoning_format    = COMMON_REASONING_FORMAT_AUTO;
        inputs.parallel_tool_calls = request.value("parallel_tool_calls",
            common_chat_templates_get_caps(tmpls).at("supports_parallel_tool_calls").get<bool>());
        const auto  params         = common_chat_templates_apply(tmpls, inputs);
        common_json triggers       = common_json::array();
        for (const auto & trigger : params.grammar_triggers) {
            common_json one = common_json::object();
            one["type"]     = trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD ? "word" : "pattern";
            one["value"]    = trigger.value;
            triggers.push_back(one);
        }
        out["lazy"]     = params.grammar_lazy;
        out["triggers"] = triggers;
        out["grammar"]  = params.grammar;
        if (!params.grammar_lazy && !params.grammar.empty()) {
            out["prompt"] = params.generation_prompt;
        }
    } catch (const std::exception & e) {
        out = failure(e);
    }
    return out;
}

int main(int argc, char ** argv) {
    const bool grammars = argc > 1 && std::string(argv[1]) == "--grammars";
    const bool cuts     = argc > 1 && std::string(argv[1]) == "--cuts";
    if (grammars || cuts) {
        argv++;
        argc--;
    }
    if (argc != 4) {
        fprintf(stderr, "usage: chat_parse [--grammars | --cuts] <template> <bos> <eos> < spec.json\n");
        return 2;
    }
    const int answer = dup(STDOUT_FILENO);
    dup2(STDERR_FILENO, STDOUT_FILENO);

    try {
        std::ifstream     file(argv[1], std::ios::binary);
        const std::string source((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        if (source.empty()) {
            fprintf(stderr, "chat_parse: cannot read %s\n", argv[1]);
            return 1;
        }
        const std::string text((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
        common_json       spec  = common_json::parse(text);
        auto              tmpls = common_chat_templates_init(/* model= */ nullptr, source, argv[2], argv[3]);

        common_json replies = common_json::object();
        if (grammars) {
            for (const auto & request : spec.at("requests")) {
                replies[request.at("name").get<std::string>()] = grammar_of(tmpls.get(), spec, request);
            }
            spec["cases"] = common_json::array();
        }
        std::string rows;
        for (const auto & test : spec.at("cases")) {
            if (cuts && std::string(argv[1]).find("/" + test.at("template").get<std::string>() + ".jinja") ==
                            std::string::npos) {
                continue;
            }
            auto inputs = one_turn();
            if (test.value("tools", true)) {
                inputs.tools = common_chat_tools_parse_oaicompat(spec.at("tools"));
            }
            inputs.tool_choice = common_chat_tool_choice_parse_oaicompat(
                test.value("tool_choice", common_json("auto")), inputs.tools);
            inputs.parallel_tool_calls = test.value("parallel_tool_calls", true);
            inputs.reasoning_format =
                common_reasoning_format_from_name(test.value("reasoning_format", std::string("auto")));

            const std::string output = test.at("output").get<std::string>();
            if (cuts) {
                rows += rows.empty() ? "" : ",\n";
                rows += common_json(test.at("name")).dump() + ": [\n";
                for (size_t at = 0; at < output.size();) {
                    at += char_len((unsigned char) output[at]);
                    std::string read[2];
                    for (const bool streamed : { true, false }) {
                        common_chat_session session(tmpls.get(), nullptr, inputs, common_chat_session_params());
                        try {
                            for (size_t from = 0; streamed && from < at;) {
                                const size_t len = char_len((unsigned char) output[from]);
                                session.feed(common_chat_input(output.substr(from, len)));
                                from += len;
                            }
                            const auto msg = session.finish(common_chat_input(streamed ? "" : output.substr(0, at)));
                            read[streamed] = row_of(at, &msg).dump();
                        } catch (const std::exception &) {
                            read[streamed] = row_of(at, nullptr).dump();
                        }
                    }
                    rows += read[1];
                    if (read[0] != read[1]) {
                        rows += ",\n[\"whole\"," + read[0].substr(1);
                    }
                    rows += at < output.size() ? ",\n" : "\n]";
                }
                continue;
            }
            common_json       reply  = common_json::object();
            {
                common_chat_session session(tmpls.get(), nullptr, inputs, common_chat_session_params());
                try {
                    reply["whole"] = message(session.finish(common_chat_input(output)));
                } catch (const std::exception & e) {
                    reply["whole"] = failure(e);
                }
            }
            {
                common_chat_session session(tmpls.get(), nullptr, inputs, common_chat_session_params());
                common_chat_msg     sent;
                common_chat_msg     last;
                const auto          send = [&](const common_chat_msg & now) {
                    for (const auto & diff : common_chat_msg_diff::compute_diffs(last, now)) {
                        sent.reasoning_content += diff.reasoning_content_delta;
                        sent.content += diff.content_delta;
                        if (diff.tool_call_index != std::string::npos) {
                            sent.tool_calls.resize(std::max(sent.tool_calls.size(), diff.tool_call_index + 1));
                            auto & call = sent.tool_calls[diff.tool_call_index];
                            call.name += diff.tool_call_delta.name;
                            call.arguments += diff.tool_call_delta.arguments;
                        }
                    }
                    last = now;
                };
                try {
                    for (size_t at = 0; at < output.size();) {
                        const size_t len = char_len((unsigned char) output[at]);
                        send(session.feed(common_chat_input(output.substr(at, len))));
                        at += len;
                    }
                    send(session.finish(common_chat_input("")));
                    reply["streamed"] = message(sent);
                } catch (const std::exception & e) {
                    reply["streamed"]          = message(sent);
                    reply["streamed"]["error"] = failure(e)["error"];
                }
            }
            replies[test.at("name").get<std::string>()] = reply;
        }
        const std::string out = cuts ? "{\n" + rows + "\n}\n" : replies.dump(2) + "\n";
        FILE *            f   = fdopen(answer, "wb");
        if (f == nullptr || fwrite(out.data(), 1, out.size(), f) != out.size() || fclose(f) != 0) {
            fprintf(stderr, "chat_parse: cannot write the answer\n");
            return 1;
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "chat_parse: %s\n", e.what());
        return 1;
    }
    return 0;
}
