//! The grammar of a turn under `tool_choice: "auto"`.
//!
//! llama-server builds the tool-call grammar for `auto` too: the turn is
//! free text until the family's call marker, and from there a call is
//! complete and matches its tool's schema. Most families run it lazily
//! (`grammar_lazy`); Qwen3-Coder's, gpt-oss's and Gemma 4's scan the
//! free text themselves. What the marker is and how calls repeat is a
//! fact about the TEMPLATE, so it is read off one here
//! ([`AutoCalls::of`]), as upstream's template analysis does.
//!
//! These rules are upstream's: Hermes/Qwen JSON blocks, Llama 3.x's bare
//! JSON, Mistral Nemo's list, Ministral 3, Mistral Small 3.2, Kimi K2, LFM2, Qwen3-Coder's tags, gpt-oss's messages, Gemma 4's
//! pairs, and the tags of GLM, Laguna, Spark, MiniMax-M2 and DeepSeek
//! V3.2 and V4 ([`super::wire`]'s `tagged`). Every other one samples its calls freely under `auto`, and
//! `docs/API.md` lists why.
//! `crate::llama_grammars` holds both the rules and the list to libllama's
//! own answer for every template llama.cpp bundles.

use std::sync::Arc;

use axum::http::StatusCode;
use frink_models::chat_template::TemplateError;
use frink_models::grammar::json_schema::{GrammarBuilder, GrammarSize};
use frink_models::grammar::{Grammar, SchemaError};
use serde_json::{json, Value};

use super::wire::m3::is_m3_call;
use super::wire::{parameters, Framing, Turn, HERMES_AUTO_OPEN};
use super::{compile, invalid, ToolSpec, SELF_REFERENCE, TOO_LARGE};
use crate::off_worker::OffWorker;
use crate::policy::parser::json_list::Wrapper;
use crate::policy::parser::ToolCallFormat;
use crate::ApiError;

/// A template whose `auto` rule this server has.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AutoCalls {
    format: ToolCallFormat,
    /// What an absent `parallel_tool_calls` means: whether the template
    /// renders a second call of one turn
    /// (`supports_parallel_tool_calls`, `common/jinja/caps.cpp`).
    parallel: bool,
    /// Qwen3-Coder only: the template has no `<think>`, and its model
    /// sometimes writes `<function=NAME>` without the `<tool_call>`
    /// before it, so that opens a call too (`is_qwen3_coder`,
    /// `common/parsers/qwen3-coder.cpp`).
    bare_invoke: bool,
    /// The tagged families only: the text between their tags.
    framing: Option<Framing>,
}

/// The string arguments of a probed call.
const PROBE_ARGS: [(&str, &str); 2] = [("probe", "x"), ("extra", "y")];
const PROBE_TOOLS: [&str; 2] = ["frink_probe_a", "frink_probe_b"];

impl AutoCalls {
    /// The rule for a template read in `format`. `render` renders a
    /// conversation with these tools offered and no generation prompt,
    /// and `source` is the template's text. With no `format`, the call it
    /// renders may still tell one.
    pub(crate) fn of(
        format: Option<ToolCallFormat>,
        source: &str,
        render: impl Fn(&[Value], &[Value]) -> Result<String, TemplateError>,
    ) -> Option<Self> {
        let args: Value = PROBE_ARGS
            .iter()
            .map(|(name, value)| (name.to_string(), json!(value)))
            .collect::<serde_json::Map<_, _>>()
            .into();
        let turn = |calls: usize| {
            let names = &PROBE_TOOLS[..calls];
            let calls: Vec<Value> = names
                .iter()
                .map(|name| {
                    json!({
                        "id": "frinkcall",
                        "type": "function",
                        "function": {"name": name, "arguments": args},
                    })
                })
                .collect();
            let tools: Vec<Value> = PROBE_TOOLS
                .iter()
                .map(|name| {
                    json!({
                        "type": "function",
                        "function": {
                            "name": name,
                            "description": "No-op probe tool.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "probe": {"type": "string"},
                                    "extra": {"type": "string"},
                                },
                            },
                        },
                    })
                })
                .collect();
            let user = json!({"role": "user", "content": "probe"});
            let before = render(std::slice::from_ref(&user), &tools).ok()?;
            let call = json!({"role": "assistant", "content": "", "tool_calls": calls});
            let mut turns = [user, call];
            let after = render(&turns, &tools).or_else(|_| {
                // K2 Horizon's template wants a thought in every turn.
                turns[1]["reasoning_content"] = json!("");
                render(&turns, &tools)
            });
            let after = after.ok()?;
            // What the call added: the tools' own listing names them too.
            let same = before
                .bytes()
                .zip(after.bytes())
                .take_while(|(a, b)| a == b)
                .count();
            let at = (0..=same).rev().find(|&i| after.is_char_boundary(i))?;
            Some(after[at..].to_string())
        };
        let one = turn(1);
        let format = format.or_else(|| written_in(one.as_deref()?))?;
        let framing = one
            .as_deref()
            .and_then(|call| Framing::of(format, source, call, PROBE_TOOLS[0], PROBE_ARGS));
        let framed = match format {
            // Told by the template's text alone.
            ToolCallFormat::Ministral3
            | ToolCallFormat::GptOss
            | ToolCallFormat::Gemma4
            | ToolCallFormat::Ling3
            | ToolCallFormat::K2Horizon
            | ToolCallFormat::KimiK2
            | ToolCallFormat::MistralSmall32
            | ToolCallFormat::Lfm2
            | ToolCallFormat::FunctionaryV31
            | ToolCallFormat::Solar
            | ToolCallFormat::Olala
            | ToolCallFormat::MuseGlimmer
            | ToolCallFormat::FunctionaryV32
            | ToolCallFormat::MiniCpm5 => true,
            ToolCallFormat::Qwen3Coder => is_coder_template(source),
            ToolCallFormat::Qwen25 => one.is_some_and(|text| is_hermes_block(&text)),
            ToolCallFormat::Llama3 => one.is_some_and(|text| is_llama_call(&text)),
            ToolCallFormat::Mistral => one.is_some_and(|text| is_mistral_list(&text)),
            ToolCallFormat::JsonList(wrapper) => {
                one.is_some_and(|text| is_wrapped_call(&text, wrapper))
            }
            ToolCallFormat::MiniMaxM3 => {
                one.is_some_and(|text| is_m3_call(&text, PROBE_TOOLS[0], PROBE_ARGS[0]))
            }
            ToolCallFormat::Glm47
            | ToolCallFormat::MiniMax
            | ToolCallFormat::SeedOss
            | ToolCallFormat::DeepSeekV32
            | ToolCallFormat::DeepSeekV4 => framing.is_some(),
            _ => false,
        };
        framed.then(|| AutoCalls {
            format,
            parallel: turn(2).is_some_and(|text| text.contains(PROBE_TOOLS[1])),
            bare_invoke: format == ToolCallFormat::Qwen3Coder && !source.contains("<think>"),
            framing,
        })
    }

    pub(crate) fn format(&self) -> ToolCallFormat {
        self.format
    }

    pub(crate) fn bare_invoke(&self) -> bool {
        self.bare_invoke
    }

    /// Whether this turn may hold several calls.
    pub(crate) fn parallel(&self, requested: Option<bool>) -> bool {
        requested.unwrap_or(self.parallel)
    }
}

/// The format of a call no marker in the prompt gave away: these templates
/// offer their tools without showing how one is called.
fn written_in(call: &str) -> Option<ToolCallFormat> {
    if is_llama_call(call) {
        return Some(ToolCallFormat::Llama3);
    }
    if is_mistral_list(call) {
        return Some(ToolCallFormat::Mistral);
    }
    [
        ToolCallFormat::Glm47,
        ToolCallFormat::DeepSeekV32,
        ToolCallFormat::DeepSeekV4,
    ]
    .into_iter()
    .find(|format| {
        let markers = format.markers();
        let param = markers.param.expect("a tagged format");
        call.contains(markers.open) && call.contains(param.open)
    })
}

/// The templates upstream reads with its Qwen3-Coder parser
/// (`common/chat.cpp`): the last test leaves out those that write no
/// newline between the tags.
pub(crate) fn is_coder_template(source: &str) -> bool {
    ["<tool_call>", "<function=", "<parameter="]
        .iter()
        .all(|tag| source.contains(tag))
        && !source.contains("'<tool_call><function=' ~ tool_call.name ~ '>'")
}

/// The templates upstream reads with its Ling 3 parser
/// (`common/chat.cpp`).
pub(crate) fn is_ling3_template(source: &str) -> bool {
    source.contains("<role>ASSISTANT</role>") && source.contains("<arg_key>")
}

/// `<tool_call>\n{"name": …, "arguments": …}` and the block's closer.
fn is_hermes_block(text: &str) -> bool {
    let Some((_, body)) = text.split_once(HERMES_AUTO_OPEN) else {
        return false;
    };
    let Some((body, _)) = body.split_once(ToolCallFormat::Qwen25.markers().close) else {
        return false;
    };
    is_probe_call(body.trim(), "arguments")
}

/// One call in the tags of `wrapper`, with an id or without.
fn is_wrapped_call(text: &str, wrapper: Wrapper) -> bool {
    let Some((_, body)) = text.split_once(wrapper.auto_open()) else {
        return false;
    };
    let body = match wrapper.tags().1 {
        "" => {
            let mut values = serde_json::Deserializer::from_str(body).into_iter::<Value>();
            let Some(Ok(_)) = values.next() else {
                return false;
            };
            &body[..values.byte_offset()]
        }
        close => match body.split_once(close) {
            Some((body, _)) => body,
            None => return false,
        },
    };
    let body = body.trim();
    let call = match wrapper.is_array() {
        true => body.strip_prefix('[').and_then(|b| b.strip_suffix(']')),
        false => Some(body),
    };
    call.is_some_and(|call| match wrapper.is_keyed_by_name() {
        true => serde_json::from_str::<Value>(call).is_ok_and(|call| {
            call.as_object().is_some_and(|o| o.len() == 1) && call[PROBE_TOOLS[0]]["probe"] == "x"
        }),
        false if wrapper == Wrapper::Cohere => {
            serde_json::from_str::<Value>(call).is_ok_and(|call| {
                call["tool_name"] == PROBE_TOOLS[0] && call["parameters"]["probe"] == "x"
            })
        }
        false => is_probe_call(call, "arguments"),
    })
}

/// `{"name": …, "parameters": …}` with no marker of its own before it.
fn is_llama_call(text: &str) -> bool {
    let Some(at) = text.find('{') else {
        return false;
    };
    let call = serde_json::Deserializer::from_str(&text[at..])
        .into_iter::<Value>()
        .next();
    call.is_some_and(|call| call.is_ok_and(|call| is_probe_call(&call.to_string(), "parameters")))
        && !text[..at].contains(ToolCallFormat::Llama3.markers().open)
}

/// `[TOOL_CALLS][{"name": …, "arguments": …, "id": …}]`.
fn is_mistral_list(text: &str) -> bool {
    let open = ToolCallFormat::Mistral.markers().open;
    let Some(list) = text.split_once(open).map(|(_, list)| list) else {
        return false;
    };
    let mut values = serde_json::Deserializer::from_str(list).into_iter::<Value>();
    let Some(Ok(Value::Array(calls))) = values.next() else {
        return false;
    };
    let keys = |call: &Value| {
        call.as_object()
            .map(|o| o.keys().cloned().collect::<Vec<_>>())
    };
    list.starts_with('[')
        && calls.len() == 1
        && keys(&calls[0]).is_some_and(|keys| keys == ["name", "arguments", "id"])
        && calls[0]["name"] == PROBE_TOOLS[0]
        && calls[0]["arguments"]["probe"] == "x"
}

/// The first probe's call: its name, then its arguments under `key`.
fn is_probe_call(body: &str, key: &str) -> bool {
    body.starts_with("{\"name\"")
        && serde_json::from_str::<Value>(body).is_ok_and(|call| {
            call.as_object().is_some_and(|o| o.len() == 2)
                && call["name"] == PROBE_TOOLS[0]
                && call[key]["probe"] == "x"
        })
}

/// Whether llama.cpp's converter stops at this too. It knows no remote
/// document, no pointer to nothing and no other type; a keyword it has
/// no rule for, it leaves out of the grammar.
fn refused_upstream(e: &SchemaError) -> bool {
    match e {
        SchemaError::RefNotFound { .. } | SchemaError::UnknownType { .. } => true,
        SchemaError::UnsupportedRef { reference } => !reference.starts_with('#'),
        _ => false,
    }
}

/// The grammar for `tools` in a turn that may end without a call.
///
/// `None` samples the call freely, for tools upstream can write a rule
/// for and this server cannot: its schema converter refuses keywords
/// llama.cpp's drops. A schema llama.cpp refuses as well is the 400
/// llama-server answers with, but for Gemma 4 and LFM2: there llama.cpp's
/// rule takes any arguments for a schema it cannot read, and so does this
/// one.
pub(crate) fn build(
    _off: &OffWorker,
    auto: &AutoCalls,
    tools: &[ToolSpec<'_>],
    parallel: bool,
    prompt: &str,
) -> Result<Option<Arc<Grammar>>, ApiError> {
    let any_schema = matches!(auto.format, ToolCallFormat::Gemma4 | ToolCallFormat::Lfm2);
    // One size for all of them, so that this stops where `compile` does.
    let mut size = GrammarSize::default();
    for tool in tools.iter().filter(|_| !any_schema) {
        let mut schema = GrammarBuilder::counting_from(size);
        let read = schema.add_schema_value("parameters", parameters(tool));
        size = schema.size();
        match read {
            Err(e) if refused_upstream(&e) => {
                return Err(invalid(
                    format!(
                        "the \"parameters\" of tool {:?} are not a schema: {e}",
                        tool.name
                    ),
                    "tools",
                ));
            }
            Ok(_) | Err(_) => {}
        }
    }
    let turn = Turn {
        forced: false,
        parallel,
        bare_invoke: auto.bare_invoke,
        framing: auto.framing.as_ref(),
    };
    match compile(tools, auto.format, turn) {
        Ok(grammar) => grammar.start(prompt).map(Some),
        Err(defect @ (StatusCode::INTERNAL_SERVER_ERROR, _)) => Err(defect),
        Err((status, axum::Json(why)))
            if [TOO_LARGE, SELF_REFERENCE]
                .contains(&why["error"]["code"].as_str().unwrap_or("")) =>
        {
            Err((status, axum::Json(why)))
        }
        Err((_, axum::Json(why))) => {
            tracing::warn!(
                "tool calls of this request are sampled without a grammar: {}",
                why["error"]["message"].as_str().unwrap_or_default()
            );
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_template::PromptTemplate;
    use crate::generate::GenerationParams;
    use crate::grammar_request::GrammarType;
    use crate::tool_grammar::format_tests::feed;
    use crate::ChatCompletionRequest;

    const QWEN3: &str = include_str!("../../tests/llama_grammars/Qwen-Qwen3-0.6B.jinja");
    const GEMMA4: &str = include_str!("../../tests/llama_grammars/google-gemma-4-31B-it.jinja");
    const CODER: &str = "{% if tools %}<tool_call>\n<function=f>\n<parameter=p>{% endif %}\
                         {% for m in messages %}{{ m.content }}{% endfor %}";

    fn params(source: &str, extra: Value) -> Result<GenerationParams, ApiError> {
        let mut body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }}],
        });
        for (key, value) in extra.as_object().unwrap() {
            body[key] = value.clone();
        }
        let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        request.generation_params_for_template(
            crate::off_worker::OffWorker::TEST,
            &PromptTemplate::as_served(source, "<s>", "</s>", serde_json::Map::new()),
            "m",
            "",
            crate::sampling_knobs::SamplerModel::absent(),
            crate::api_keys::PriorityCap::NONE,
        )
    }

    const CALL: &str =
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}\n</tool_call>";

    /// A turn with no call ends as it always did, and one with a call
    /// may only write what the schema allows, then end or call again.
    #[test]
    fn an_auto_turn_may_end_without_a_call_and_holds_a_call_to_its_schema() {
        for extra in [json!({}), json!({"tool_choice": "auto"})] {
            let params = params(QWEN3, extra).unwrap();
            assert_eq!(params.grammar_type, GrammarType::ToolCalls);
            let grammar = params.grammar.unwrap();
            assert!(grammar.allows_eog());
            assert!(feed(&grammar, &["The sea is ", "{\"wide\"}."]).unwrap());
            assert!(feed(&grammar, &["Sure.\n", CALL]).unwrap());
            assert!(feed(&grammar, &[CALL, "\n", CALL]).unwrap());
            assert!(feed(&grammar, &[CALL, "\nDone."]).is_err());
            let head = "<tool_call>\n{\"name\": \"";
            assert!(feed(&grammar, &[head, "delete_file"]).is_err());
            assert!(feed(&grammar, &[head, "get_weather\", \"arguments\": {}"]).is_err());
            // Ending inside the call is what the grammar forbids.
            assert!(!feed(&grammar, &[head]).unwrap());
        }
    }

    /// The `</tool_call>` stop ends a turn at its first call, so it goes
    /// where the grammar lets a second one follow, and only there. The
    /// caller's own stop strings stay.
    #[test]
    fn the_closing_marker_stops_a_turn_only_when_one_call_is_all_it_may_hold() {
        let stops = |source: &str, extra: Value| params(source, extra).unwrap().stop;
        let marker = "</tool_call>".to_string();
        assert!(!stops(QWEN3, json!({})).contains(&marker));
        assert!(stops(QWEN3, json!({"parallel_tool_calls": false})).contains(&marker));
        assert!(stops(QWEN3, json!({"stop": [marker]})).contains(&marker));
        assert!(stops(QWEN3, json!({"stop": ["END"]})).contains(&"END".to_string()));
        // One of its arguments may hold the marker, so it never stops
        // one of these.
        for choice in ["auto", "required"] {
            let one = json!({"tool_choice": choice, "parallel_tool_calls": false});
            assert!(!stops(CODER, one).contains(&marker), "{choice}");
        }
        // It is all that closes a GLM call, MiniMax-M3's closer ends in
        // it, and no other format writes it.
        for wire in [
            "<tool_call>f<arg_key>a</arg_key>",
            "]<]minimax[>[<tool_call>",
            "<minimax:tool_call>",
            "[TOOL_CALLS]",
        ] {
            let source = format!("{{% if tools %}}{wire}{{% endif %}}");
            for extra in [json!({}), json!({"parallel_tool_calls": false})] {
                assert!(!stops(&source, extra).contains(&marker), "{wire}");
            }
        }
        // Without tools in the template the prompt asks for one call.
        assert!(stops("{{ messages }}", json!({})).contains(&marker));
    }

    /// Qwen3-Coder's rule: free text until `<tool_call>`, or, without a
    /// `<think>` in the template, until a tool's whole opener. One call
    /// grammar for every `tool_choice`, which only decides whether the
    /// turn may end in that text, and it runs inside a thought.
    #[test]
    fn a_coder_turn_is_free_text_until_a_call_under_every_choice() {
        let body = "<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>";
        let call = format!("<tool_call>\n{body}");
        let thinker = format!("{CODER}<think>");
        for (choice, forced) in [
            (json!("auto"), false),
            (json!("required"), true),
            (
                json!({"type": "function", "function": {"name": "get_weather"}}),
                true,
            ),
        ] {
            for (source, bare) in [(CODER, true), (thinker.as_str(), false)] {
                let params = params(source, json!({"tool_choice": choice})).unwrap();
                assert!(!params.constraint_waits_for_reasoning());
                let g = params.grammar.unwrap();
                let whole = |pieces: &[&str]| feed(&g, pieces).unwrap_or(false);
                assert!(whole(&["#include <functional> ", &call]));
                assert_eq!(whole(&["no call"]), !forced);
                assert_eq!(feed(&g, &["x ", body, "\n."]).is_err(), bare);
                assert!(feed(&g, &["<tool_call>\n<function=delete"]).is_err());
            }
        }
        let calls = |extra: Value| {
            let g = params(CODER, extra).unwrap().grammar.unwrap();
            feed(&g, &[&call, "\n", &call]).unwrap_or(false)
        };
        for choice in ["auto", "required"] {
            assert!(calls(
                json!({"tool_choice": choice, "parallel_tool_calls": true})
            ));
            assert!(!calls(
                json!({"tool_choice": choice, "parallel_tool_calls": false})
            ));
        }
    }

    /// Nothing else gains a grammar: no tools in use, a template of a
    /// family without its rule here, or a request with a constraint of
    /// its own.
    #[test]
    fn only_tools_in_use_on_a_known_template_bring_the_grammar() {
        let grammar = |source: &str, extra: Value| params(source, extra).unwrap().grammar;
        assert!(grammar(QWEN3, json!({"tool_choice": "none"})).is_none());
        assert!(grammar(QWEN3, json!({"tools": []})).is_none());
        let minimax = "{% if tools %}<minimax:tool_call>{% endif %}";
        assert!(grammar(minimax, json!({})).is_none());
        let own = params(QWEN3, json!({"grammar": "root ::= \"a\""})).unwrap();
        assert_eq!(own.grammar_type, GrammarType::User);
        let json_mode = params(QWEN3, json!({"response_format": {"type": "json_object"}})).unwrap();
        assert_eq!(json_mode.grammar_type, GrammarType::OutputFormat);
    }

    /// A schema only this server cannot convert leaves the call free; one
    /// llama-server refuses is a 400.
    #[test]
    fn a_schema_is_refused_only_where_llama_server_refuses_it() {
        let with = |schema: Value| {
            params(
                QWEN3,
                json!({"tools": [{"type": "function",
                                  "function": {"name": "f", "parameters": schema}}]}),
            )
        };
        let free = with(json!({"allOf": [{"type": "object"}]})).unwrap();
        assert!(free.grammar.is_none());
        assert!(!free.stop.contains(&"</tool_call>".to_string()));
        let (status, axum::Json(body)) = with(json!({"type": "banana"})).err().unwrap();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["param"], "tools");
    }

    /// A schema whose grammar doubles at every level (#939) is a 400 that
    /// names its tool, under `auto` as under a forced choice, and so are
    /// tools that are too much only together.
    ///
    /// Sabotage: leave the `TOO_LARGE` arm out of `build`; give each Gemma 4
    /// tool a size of its own; red. Do not take the counting out: the
    /// deeper schema would use up the machine's memory.
    #[test]
    fn tools_that_make_too_large_a_grammar_are_refused_by_name() {
        let nested = |levels: usize| {
            (0..levels).fold(json!({"type": "string"}), |inner, _| {
                json!({"type": ["object", "object"], "properties": {"a": inner}, "required": ["a"]})
            })
        };
        let tools = |levels: usize, count: usize| -> Vec<Value> {
            (0..count)
                .map(|i| {
                    let schema = json!({"type": "object", "properties": {"a": nested(levels)}});
                    json!({"type": "function", "function": {
                        "name": format!("tool_{i}"), "parameters": schema,
                    }})
                })
                .collect()
        };
        let cases = [QWEN3, GEMMA4].map(|t| [(t, "auto"), (t, "required")]);
        for (template, choice) in cases.into_iter().flatten() {
            let ask = |levels, count| {
                let extra = json!({"tools": tools(levels, count), "tool_choice": choice});
                params(template, extra)
            };
            assert!(ask(6, 2).expect("small enough").grammar.is_some());
            for (levels, count, named) in [(30, 1, "tool_0"), (10, 12, "tool_")] {
                let Err((status, axum::Json(body))) = ask(levels, count) else {
                    panic!("{choice}: {levels} levels in {count} tools were served");
                };
                assert_eq!(status, StatusCode::BAD_REQUEST);
                assert_eq!(body["error"]["code"], TOO_LARGE, "{body}");
                let message = body["error"]["message"].as_str().unwrap();
                assert!(message.contains(named), "{message}");
            }
        }
    }

    /// A tool the GBNF parser's own limit stops is named too, among others
    /// that are fine.
    ///
    /// Sabotage: answer `TooLarge` from `finish` with the 500; red.
    #[test]
    fn a_tool_of_too_many_optional_parameters_is_refused_by_name() {
        let tool = |name: &str, n: usize| {
            let names = (0..n).map(|i| (format!("p{i}"), json!({"type": "string"})));
            let properties: serde_json::Map<String, Value> = names.collect();
            json!({"type": "function", "function": {"name": name, "parameters": {
                "type": "object", "properties": properties,
            }}})
        };
        // Gemma 4's members nest a group for each.
        let cases = [(QWEN3, 8000), (GEMMA4, 1100)];
        for ((source, wide), choice) in cases.iter().flat_map(|c| [(c, "auto"), (c, "required")]) {
            let tools = json!([tool("small", 3), tool("wide", *wide), tool("last", 2)]);
            let extra = json!({"tools": tools, "tool_choice": choice});
            let Err((status, axum::Json(body))) = params(source, extra) else {
                panic!("{choice}: served");
            };
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert_eq!(body["error"]["code"], TOO_LARGE, "{body}");
            let message = body["error"]["message"].as_str().unwrap();
            assert!(message.contains("\"wide\""), "{message}");
            assert!(message.contains("optional properties"), "{message}");
        }
    }

    /// A `$ref` that leads only to itself makes a rule that is its own
    /// first symbol. It was a 500 in every format. libllama refuses the
    /// grammar the pin writes for each of these, and llama-server then
    /// answers with an invalid request.
    #[test]
    fn a_schema_that_refers_only_to_itself_is_refused_by_name() {
        let to_x = json!({"$ref": "#/$defs/x"});
        let object = json!({"type": "object", "properties": {"b": {}}});
        let with =
            |defs: Value| json!({"type": "object", "properties": {"a": to_x}, "$defs": defs});
        let refused = [
            with(json!({"x": to_x})),
            with(json!({"x": {"anyOf": [to_x, object]}})),
            with(json!({"x": {"anyOf": [object, to_x]}})),
            with(json!({"x": {"$ref": "#/$defs/y"}, "y": to_x})),
            json!({"type": "object", "properties": {"a": {"$ref": "#/properties/a"}}}),
        ];
        // A list of itself is an ordinary schema.
        let served = with(json!({"x": {"type": "object", "properties": {"next": to_x}}}));
        let coder = include_str!("../../tests/llama_grammars/Qwen3-Coder.jinja");
        let harmony = include_str!("../../tests/llama_grammars/openai-gpt-oss-120b.jinja");
        for source in [GEMMA4, QWEN3, coder, harmony] {
            for choice in ["auto", "required"] {
                let ask = |schema: &Value| {
                    let tool = |name: &str, parameters: &Value| {
                        json!({"type": "function",
                               "function": {"name": name, "parameters": parameters}})
                    };
                    let tools = json!([tool("first", &object), tool("loop", schema)]);
                    params(source, json!({"tools": tools, "tool_choice": choice}))
                };
                assert!(ask(&served).is_ok_and(|p| p.grammar.is_some()), "{choice}");
                for schema in &refused {
                    let Err((status, axum::Json(body))) = ask(schema) else {
                        panic!("{choice}: served {schema}");
                    };
                    assert_eq!(status, StatusCode::BAD_REQUEST, "{schema}: {body}");
                    assert_eq!(body["error"]["code"], SELF_REFERENCE, "{body}");
                    let message = body["error"]["message"].as_str().unwrap();
                    assert!(message.contains("\"loop\""), "{message}");
                }
            }
        }
    }

    /// A length limit past the parser's 2000 was a 500 for a tool.
    #[test]
    fn a_tool_with_a_long_length_limit_is_a_400() {
        let schema = json!({"type": "object", "properties": {
            "note": {"type": "string", "maxLength": 5000},
        }});
        for choice in ["auto", "required"] {
            let tool = json!({"name": "save", "parameters": schema});
            let tools = json!([{"type": "function", "function": tool}]);
            let extra = json!({"tools": tools, "tool_choice": choice});
            let Err((status, axum::Json(body))) = params(QWEN3, extra) else {
                panic!("{choice}: served");
            };
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            let message = body["error"]["message"].as_str().unwrap();
            assert!(
                message.contains("\"save\"") && message.contains("maxLength"),
                "{message}"
            );
        }
    }
}
