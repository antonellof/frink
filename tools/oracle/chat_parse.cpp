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
//   chat_parse --continued <template> <bos> <eos> < continued.json > stops.json
//
// The reply to a request whose last message is the assistant's. A case
// names its "template" and that message's "text", "in" its "content"
// (after the "thought" it names) or its "reasoning_content", and may have
// "tools": false. The message
// is stopped after each character of the text in turn, and the model
// writes the rest. `rows` has one row a stop, [bytes, start, rest]:
// `start` is the message a stream goes on from, and `rest` what its
// deltas add up to at the end. `echo` is what they add up to under
// "echo": true, and `whole` the finished message, both the same wherever
// it stopped. `prompt` is the generation prompt up to the text. Every stop
// is run to every cut after it, with and without "echo"; a finished
// message that depends on the stop, or deltas that do not add up to it
// less `start`, are an error.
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
#include <map>
#include <regex>
#include <sstream>
#include <stdexcept>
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
        // The model's own: llama-server makes one up for a call without.
        if (!call.id.empty()) {
            one["id"] = call.id;
        }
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

// What a client adds up from the deltas of a stream.
struct added_up {
    common_chat_msg last;
    common_chat_msg sent;

    void add(const common_chat_msg & now) {
        for (const auto & diff : common_chat_msg_diff::compute_diffs(last, now)) {
            sent.reasoning_content += diff.reasoning_content_delta;
            sent.content += diff.content_delta;
            if (diff.tool_call_index != std::string::npos) {
                sent.tool_calls.resize(std::max(sent.tool_calls.size(), diff.tool_call_index + 1));
                auto & call = sent.tool_calls[diff.tool_call_index];
                // A call whose own id arrives after its name is announced
                // twice, by the whole name.
                if (!diff.tool_call_delta.name.empty()) {
                    call.name = diff.tool_call_delta.name;
                }
                if (!diff.tool_call_delta.id.empty()) {
                    call.id = diff.tool_call_delta.id;
                }
                call.arguments += diff.tool_call_delta.arguments;
            }
        }
        last = now;
    }
};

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

// `grammar` with its `until-N` rules numbered in the order the other rules
// name them. libllama's own numbers follow the order the compiler evaluates
// arguments in, which GCC and Clang do not share.
static std::string renumbered(const std::string & grammar) {
    static const std::regex            until("until-([0-9]+)");
    const std::string                  is = " ::= ";
    std::map<std::string, std::string> rules;
    std::istringstream                 lines(grammar);
    for (std::string line; std::getline(lines, line);) {
        const auto at = line.find(is);
        if (at == std::string::npos) {
            throw std::runtime_error("a rule on two lines: " + line);
        }
        rules[line.substr(0, at)] = line.substr(at + is.size());
    }
    std::map<std::string, std::string> number;
    for (const auto & [name, body] : rules) {
        if (name.rfind("until-", 0) == 0) {
            continue;
        }
        for (std::sregex_iterator m(body.begin(), body.end(), until), end; m != end; ++m) {
            number.emplace((*m)[1], std::to_string(number.size() + 1));
        }
    }
    // One that no rule names comes after them, by its text.
    std::map<std::string, std::string> unnamed;
    for (const auto & [name, body] : rules) {
        std::smatch m;
        if (std::regex_search(name, m, until) && !number.count(m[1])) {
            unnamed[m[1]] += name.substr(m.length()) + is + std::regex_replace(body, until, "until-N") + "\n";
        }
    }
    std::multimap<std::string, std::string> by_text;
    for (const auto & [n, text] : unnamed) {
        by_text.emplace(text, n);
    }
    for (const auto & [text, n] : by_text) {
        number.emplace(n, std::to_string(number.size() + 1));
    }
    const auto rename = [&](const std::string & text) {
        std::string out;
        size_t      from = 0;
        for (std::sregex_iterator m(text.begin(), text.end(), until), end; m != end; ++m) {
            out += text.substr(from, m->position() - from) + "until-" + number.at((*m)[1]);
            from = m->position() + m->length();
        }
        return out + text.substr(from);
    };
    std::map<std::string, std::string> renamed;
    for (const auto & [name, body] : rules) {
        renamed[rename(name)] = rename(body);
    }
    std::string out;
    for (const auto & [name, body] : renamed) {
        out += name + is + body + "\n";
    }
    return out;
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
        out["grammar"]  = renumbered(params.grammar);
        if (!params.grammar_lazy && !params.grammar.empty()) {
            out["prompt"] = params.generation_prompt;
        }
    } catch (const std::exception & e) {
        out = failure(e);
    }
    return out;
}

// `text` without `start`, which a client already has; nullptr where it
// does not begin with it.
static const char * less(const std::string & text, const std::string & start) {
    return text.compare(0, start.size(), start) == 0 ? text.c_str() + start.size() : nullptr;
}

// What the deltas from `start` to `end` add up to: the new text, and each
// call that gained something or was the last, by its whole name.
static bool is_rest(const common_chat_msg & sent, const common_chat_msg & start, const common_chat_msg & end) {
    const char * thought = less(end.reasoning_content, start.reasoning_content);
    const char * content = less(end.content, start.content);
    if (!thought || !content || sent.reasoning_content != thought || sent.content != content) {
        return false;
    }
    const size_t had = start.tool_calls.size();
    for (size_t i = 0; i < end.tool_calls.size(); i++) {
        const common_chat_tool_call got  = i < sent.tool_calls.size() ? sent.tool_calls[i] : common_chat_tool_call();
        const char *                rest = less(end.tool_calls[i].arguments, i < had ? start.tool_calls[i].arguments : "");
        // One that came with its own id is not announced again.
        if (i + 1 == had && rest && got.name.empty() && !start.tool_calls[i].id.empty() && got.arguments == rest) {
            continue;
        }
        if (i + 1 < had ? !got.name.empty() || !got.arguments.empty() :
                          !rest || got.name != end.tool_calls[i].name || got.arguments != rest) {
            return false;
        }
    }
    return true;
}

static std::string continued(const common_chat_templates * tmpls, const common_json & spec, const common_json & test) {
    const std::string text  = test.at("text").get<std::string>();
    const std::string field = test.at("in").get<std::string>();
    std::vector<size_t> ends;
    for (size_t at = 0; at < text.size();) {
        at += char_len((unsigned char) text[at]);
        ends.push_back(at);
    }
    const auto session_at = [&](size_t stop, bool echo) {
        auto        inputs  = one_turn();
        common_json partial = common_json::object();
        partial["role"]     = "assistant";
        partial["content"]  = "";
        if (test.contains("thought")) {
            partial["reasoning_content"] = test.at("thought");
        }
        partial[field]      = text.substr(0, stop);
        common_json messages = common_json::array();
        messages.push_back(partial);
        inputs.messages.push_back(common_chat_msgs_parse_oaicompat(messages).back());
        if (test.value("tools", true)) {
            inputs.tools              = common_chat_tools_parse_oaicompat(spec.at("tools"));
        }
        inputs.tool_choice            = COMMON_CHAT_TOOL_CHOICE_AUTO;
        inputs.parallel_tool_calls    = test.value("parallel_tool_calls", true);
        inputs.reasoning_format       =
            common_reasoning_format_from_name(test.value("reasoning_format", std::string("auto")));
        inputs.add_generation_prompt  = false;
        inputs.continue_final_message = common_chat_continuation_parse(common_json(field));
        common_chat_session_params params;
        params.echo = echo;
        return common_chat_session(tmpls, nullptr, inputs, params);
    };
    // The finished message at each cut, read after the first stop.
    std::vector<std::string> finished(ends.size());
    std::string              rows, echoed, prompt;
    for (size_t s = 0; s < ends.size(); s++) {
        common_json row = common_json::array();
        row.push_back(ends[s]);
        for (const bool echo : { false, true }) {
            std::string at_end;
            auto session = session_at(ends[s], echo);
            if (s == 0 && !echo) {
                prompt = session.generation_prompt();
                prompt.resize(prompt.size() - ends[0]);
            }
            const common_chat_msg start = session.msg();
            if (!echo) {
                row.push_back(row_of(ends[s], &start));
            }
            added_up client;
            client.last = start;
            // The server gives a call without an id one, on every
            // message but the first, so a call that was there is
            // announced again.
            const auto numbered = [](common_chat_msg msg) {
                for (auto & call : msg.tool_calls) {
                    call.id = call.id.empty() ? "new" : call.id;
                }
                return msg;
            };
            for (size_t c = s; c < ends.size(); c++) {
                if (c > s) {
                    client.add(numbered(session.feed(common_chat_input(text.substr(ends[c - 1], ends[c] - ends[c - 1])))));
                }
                added_up    now = client;
                std::string one;
                bool        rest = true;
                try {
                    auto       ended = session;
                    const auto msg   = ended.finish(common_chat_input(""));
                    one              = row_of(ends[c], &msg).dump();
                    now.add(numbered(msg));
                    rest = is_rest(now.sent, start, msg);
                } catch (const std::exception & e) {
                    one = failure(e).dump();
                }
                if (s == 0 && !echo) {
                    finished[c] = one;
                }
                if (one != finished[c] || !rest) {
                    throw std::runtime_error("stopped at " + std::to_string(ends[s]) + (echo ? " with echo" : "") +
                                             ", cut at " + std::to_string(ends[c]) + ": finished as " + one +
                                             ", at first as " + finished[c] + ", sent " +
                                             row_of(ends[c], &now.sent).dump());
                }
                at_end = row_of(ends[c], &now.sent).dump();
            }
            if (!echo) {
                row.push_back(common_json::parse(at_end));
            } else {
                echoed = at_end;
            }
        }
        rows += (s ? ",\n" : "") + row.dump();
    }
    return "{\"prompt\": " + common_json(prompt).dump() + ",\n\"whole\": " + finished.back() + ",\n\"echo\": " +
           echoed + ",\n\"rows\": [\n" + rows + "\n]}";
}

int main(int argc, char ** argv) {
    const bool grammars = argc > 1 && std::string(argv[1]) == "--grammars";
    const bool stops    = argc > 1 && std::string(argv[1]) == "--continued";
    const bool cuts     = stops || (argc > 1 && std::string(argv[1]) == "--cuts");
    if (grammars || cuts) {
        argv++;
        argc--;
    }
    if (argc != 4) {
        fprintf(stderr, "usage: chat_parse [--grammars | --cuts | --continued] <template> <bos> <eos> < spec.json\n");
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
            if (stops) {
                rows += (rows.empty() ? "" : ",\n") + common_json(test.at("name")).dump() + ": " +
                        continued(tmpls.get(), spec, test);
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
                added_up            client;
                try {
                    for (size_t at = 0; at < output.size();) {
                        const size_t len = char_len((unsigned char) output[at]);
                        client.add(session.feed(common_chat_input(output.substr(at, len))));
                        at += len;
                    }
                    client.add(session.finish(common_chat_input("")));
                    reply["streamed"] = message(client.sent);
                } catch (const std::exception & e) {
                    reply["streamed"]          = message(client.sent);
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
