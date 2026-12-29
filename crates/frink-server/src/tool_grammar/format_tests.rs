//! One table, walked by every test here: for each of the
//! wire formats this server parses, either a forced call it can WRITE and
//! read back, or the refusal that names the format.
//!
//! The table is the third structure on purpose. [`super::wire`] derives
//! the grammar from `ToolCallFormat::markers()`, and the parser reads by
//! the same values, so the two cannot disagree with each other -- but
//! they could agree and both be wrong about what a checkpoint actually
//! emits. The `call` strings below are written the way the family's own
//! template writes one, and each says where it was checked.

use frink_models::grammar::Grammar;

use super::wire::Turn;
use super::{compile, Forced, ToolSpec};
use crate::output::{parse_output, OutputPosture};
use crate::policy::parser::json_list::Wrapper;
use crate::policy::parser::tool_call::{ToolCallEvent, ToolCallParser, ToolSchema};
use crate::policy::parser::{gemma, harmony};
use crate::policy::parser::{ReasoningFormat, ToolCallFormat};
use crate::{ApiError, ToolDef, ToolFunctionDef};

/// The generation prompt of a turn that continues nothing.
fn prompt_of(format: ToolCallFormat) -> &'static str {
    match format {
        ToolCallFormat::GptOss => harmony::PROMPT,
        ToolCallFormat::Gemma4 => gemma::PROMPT,
        _ => "",
    }
}

/// [`build`] for a format alone: no template, one call.
pub(super) fn build_one(
    forced: Forced<'_>,
    tools: &[ToolSpec<'_>],
    format: ToolCallFormat,
) -> Result<std::sync::Arc<Grammar>, ApiError> {
    super::build(
        crate::off_worker::OffWorker::TEST,
        forced,
        tools,
        format,
        None,
        false,
        prompt_of(format),
    )
}

/// Drive `text` through the grammar the way a decode loop would, one
/// piece at a time, and report whether the parse is complete.
pub(super) fn feed(grammar: &Grammar, pieces: &[&str]) -> Result<bool, String> {
    let mut g = grammar.clone();
    for (i, piece) in pieces.iter().enumerate() {
        g.accept_token(i as u32, piece.as_bytes())
            .map_err(|e| format!("piece {piece:?}: {e}"))?;
    }
    Ok(g.allows_eog())
}

/// The tool every sample calls: one required string, one optional
/// integer. The integer is what catches a format whose values are text
/// -- `3` has to arrive as a number, not as `"3"`.
fn weather_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer"},
        },
        "required": ["city"],
        "additionalProperties": false,
    })
}

/// What every sample's call must be read back as, in every format.
const EXPECTED_ARGUMENTS: &str = r#"{"city":"Rome","days":3}"#;

/// One format's canonical call.
struct Sample {
    /// A served-model name that [`ToolCallFormat::infer`] resolves to
    /// this format, so the test walks the same path a request does.
    /// Inkling's is named by its template alone, and its name here is
    /// only a label.
    model: &'static str,
    /// What a real turn of this family writes before the call.
    ///
    /// A lazy trigger exists so the model may talk first, and for a
    /// family whose reasoning block is opened by the PROMPT that talk
    /// ends the way the checkpoint ends it. MiniMax-M2 is the one that
    /// has to say so: its reasoning is always-open and it declares no
    /// tool marker that closes it, so a call written before `</think>`
    /// is thinking as far as this server is concerned -- for a forced
    /// call exactly as for an unforced one.
    prose: &'static str,
    /// A complete `get_weather` call, written the way this family's own
    /// template writes one.
    call: &'static str,
    /// A call that is nearly right -- a required argument dropped, or a
    /// tool that was never offered -- and must be refused.
    near_miss: &'static str,
}

/// The formats, and what a forced call in each looks like.
///
/// Exhaustive with no `_` arm: a new wire format has to be given a
/// sample here, or declared unforceable, before this compiles.
fn sample(format: ToolCallFormat) -> Option<Sample> {
    match format {
        // Hermes/Qwen2.5, Llama 3 and Mistral: the three whose payload
        // is a JSON object, forced since this module existed.
        ToolCallFormat::Qwen25 => Some(Sample {
            model: "qwen2.5-7b-instruct",
            prose: "Let me look that up. ",
            call: r#"<tool_call>{"name": "get_weather", "arguments": {"city": "Rome", "days": 3}}</tool_call>"#,
            near_miss: r#"<tool_call>{"name": "get_weather", "arguments": {"days""#,
        }),
        ToolCallFormat::Llama3 => Some(Sample {
            model: "llama-3.1-8b-instruct",
            prose: "Let me look that up. ",
            call: r#"{"name": "get_weather", "parameters": {"city": "Rome", "days": 3}}"#,
            near_miss: r#"{"name": "get_weather", "parameters": {"days""#,
        }),
        ToolCallFormat::Mistral => Some(Sample {
            model: "mistral-7b-instruct",
            prose: "Let me look that up. ",
            call: r#"[TOOL_CALLS] [{"name": "get_weather", "arguments": {"city": "Rome", "days": 3}}]"#,
            near_miss: r#"[TOOL_CALLS] {"name""#,
        }),

        // The element grammars. Every one of these was checked against
        // llama.cpp's `common/chat.cpp` builder for the same family:
        // `common_chat_params_init_qwen3_coder` writes
        // `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n`,
        // and the frink parser's own `wire_for` fixture in
        // `policy::parser::tool_call` agrees.
        ToolCallFormat::Qwen3Coder => Some(Sample {
            model: "qwen3-coder-30b",
            prose: "Let me look that up. ",
            call: "<tool_call>\n<function=get_weather>\n\
                   <parameter=city>\nRome\n</parameter>\n\
                   <parameter=days>\n3\n</parameter>\n\
                   </function>\n</tool_call>",
            near_miss: "<tool_call>\n<function=get_weather>\n<parameter=days>",
        }),
        ToolCallFormat::Glm47 | ToolCallFormat::Ling3 => Some(Sample {
            model: "glm-4.7",
            prose: "Let me look that up. ",
            call: "<tool_call>get_weather\n\
                   <arg_key>city</arg_key><arg_value>Rome</arg_value>\n\
                   <arg_key>days</arg_key><arg_value>3</arg_value>\n\
                   </tool_call>",
            near_miss: "<tool_call>get_weather\n<arg_key>days</arg_key>",
        }),
        ToolCallFormat::MiniCpm5 => Some(Sample {
            model: "MiniCPM5-1B",
            prose: "Let me look that up. ",
            call: "<function name=\"get_weather\"><param name=\"city\">Rome</param>\
                   <param name=\"days\">3</param></function>",
            near_miss: "<function name=\"get_weather\"><param name=\"when\"",
        }),
        ToolCallFormat::MiniMax => Some(Sample {
            model: "minimax-m2",
            // MiniMax-M2's reasoning block is opened by the prompt, so
            // a turn closes it before it calls anything. See `prose`.
            prose: "Let me look that up.</think>",
            call: "<minimax:tool_call><invoke name=\"get_weather\">\
                   <parameter name=\"city\">Rome</parameter>\
                   <parameter name=\"days\">3</parameter>\
                   </invoke></minimax:tool_call>",
            near_miss: "<minimax:tool_call><invoke name=\"get_weather\">\
                        <parameter name=\"days\"",
        }),
        ToolCallFormat::DeepSeekV32 => Some(Sample {
            model: "deepseek-v3.2",
            prose: "Let me look that up. ",
            call: "<｜DSML｜function_calls><｜DSML｜invoke name=\"get_weather\">\
                   <｜DSML｜parameter name=\"city\">Rome</｜DSML｜parameter>\
                   <｜DSML｜parameter name=\"days\">3</｜DSML｜parameter>\
                   </｜DSML｜invoke></｜DSML｜function_calls>",
            near_miss: "<｜DSML｜function_calls><｜DSML｜invoke name=\"get_weather\">\
                        <｜DSML｜parameter name=\"days\"",
        }),

        ToolCallFormat::DeepSeekV4 => Some(Sample {
            model: "deepseek-v4",
            prose: "Let me look that up. ",
            call: "<｜DSML｜tool_calls><｜DSML｜invoke name=\"get_weather\">\
                   <｜DSML｜parameter name=\"city\">Rome</｜DSML｜parameter>\
                   <｜DSML｜parameter name=\"days\">3</｜DSML｜parameter>\
                   </｜DSML｜invoke></｜DSML｜tool_calls>",
            near_miss: "<｜DSML｜tool_calls><｜DSML｜invoke name=\"get_weather\">\
                        <｜DSML｜parameter name=\"days\"",
        }),

        // gpt-oss. `common_chat_params_init_gpt_oss` writes the same
        // header -- `<|channel|>(commentary|analysis) to=functions.NAME
        // [<|constrain|>TYPE] <|message|>ARGS` -- and leaves the
        // `<|call|>` after it, which ends the turn, to the model.
        ToolCallFormat::GptOss => Some(Sample {
            model: "gpt-oss-20b",
            prose: "<|channel|>analysis<|message|>Let me look that up.<|end|><|start|>assistant",
            call: "<|channel|>commentary to=functions.get_weather <|constrain|>json\
                   <|message|>{\"city\": \"Rome\", \"days\": 3}",
            near_miss: "<|channel|>commentary to=functions.get_weather<|message|>{\"days\"",
        }),

        // MiniMax-M3, whose element grammar is M2's with every tag
        // behind the `]<]minimax[>[` namespace. The shape is the
        // parser's own `M3_*` constants, and its fixture in
        // `policy::parser::tool_call` writes a call the same way.
        ToolCallFormat::MiniMaxM3 => Some(Sample {
            model: "minimax-m3",
            prose: "Let me look that up. ",
            call: "]<]minimax[>[<tool_call>\
                   ]<]minimax[>[<invoke name=\"get_weather\">\
                   ]<]minimax[>[<city>Rome]<]minimax[>[</city>\
                   ]<]minimax[>[<days>3]<]minimax[>[</days>\
                   ]<]minimax[>[</invoke>]<]minimax[>[</tool_call>",
            near_miss: "]<]minimax[>[<tool_call>\
                        ]<]minimax[>[<invoke name=\"get_weather\">\
                        ]<]minimax[>[<days>",
        }),

        // Gemma 4. The call is the chat template's own
        // `'<|tool_call>call:' + name + '{'`, then
        // `key:format_argument(value, escape_keys=False)` per argument
        // `| dictsort`ed, then `'}<tool_call|>'` -- read off
        // `gemma-4-E2B-it`'s embedded template, and exercised against
        // that checkpoint through the server.
        ToolCallFormat::Gemma4 => Some(Sample {
            model: "gemma-4-e2b-it",
            prose: "<|channel>thought\nLet me look that up.<channel|>",
            call: "<|tool_call>call:get_weather{city:<|\"|>Rome<|\"|>,days:3}<tool_call|>",
            near_miss: "<|tool_call>call:get_weather{days:",
        }),

        // Inkling, as `common/parsers/inkling.cpp` reads a call: each
        // block behind its own header, the name before the marker left
        // out as the research model leaves it (upstream's test "does
        // not write the name before the tool token"). Sabotage: close
        // the forced call with `<|end|>` in `wire::inkling`; red.
        ToolCallFormat::Inkling => Some(Sample {
            model: "Inkling-2-Small",
            prose: "<|message_model|><|content_text|>Let me look that up. <|end_message|>",
            call: "<|message_model|><|content_invoke_tool_json|>\
                   {\"name\":\"get_weather\",\"args\":{\"city\":\"Rome\",\"days\":3}}\
                   <|end_message|>",
            near_miss: "<|message_model|><|content_invoke_tool_json|>\
                        {\"name\":\"get_weather\",\"args\":{\"days\"",
        }),

        // Ministral 3, as `common/parsers/ministral3.cpp` reads a call.
        // Sabotage: leave `[ARGS]` out in `wire::named`; red.
        ToolCallFormat::Ministral3 => Some(Sample {
            model: "Mistral-5",
            prose: "[THINK]They want the weather.[/THINK]Let me look that up. ",
            call: "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Rome\",\"days\":3}",
            near_miss: "[TOOL_CALLS]get_weather[ARGS]{\"days\"",
        }),

        // Mistral Small 3.2, as `tests/test-chat.cpp` has its call.
        // Sabotage: ask for the id before the name in `wire::headed`; red.
        ToolCallFormat::MistralSmall32 => Some(Sample {
            model: "Mistral-Small-3.2-24B",
            prose: "Let me look.",
            call: "[TOOL_CALLS]get_weather[CALL_ID]abcdefghi[ARGS]{\"city\":\"Rome\",\"days\":3}",
            near_miss: "[TOOL_CALLS]get_weather[CALL_ID]abcdefghi[ARGS]{\"days\"",
        }),

        // LFM2, as `common/parsers/lfm2.cpp` reads a call.
        // Sabotage: let a string argument be any value in `wire::lfm2`; red.
        ToolCallFormat::Lfm2 => Some(Sample {
            model: "LFM2.5-8B",
            prose: "Let me look.",
            call: "<|tool_call_start|>[get_weather(city='Rome', days=3)]<|tool_call_end|>",
            near_miss: "<|tool_call_start|>[get_weather(city=3",
        }),

        // Functionary v3.1, as its template writes a call.
        // Sabotage: leave `>` out in `wire::headed`; red.
        ToolCallFormat::FunctionaryV31 => Some(Sample {
            model: "Functionary-v3.1",
            prose: "Let me look.",
            call: "<function=get_weather>{\"city\":\"Rome\",\"days\":3}</function>",
            near_miss: "<function=get_weather>{\"days\"",
        }),

        // Solar Open, as its template writes a call.
        // Sabotage: leave the section out in `wire::headed`; red.
        ToolCallFormat::Solar => Some(Sample {
            model: "Solar-Open",
            prose: "Let me look.",
            call: "<|tool_calls|><|tool_call:begin|>abc<|tool_call:name|>get_weather\
                   <|tool_call:args|>{\"city\":\"Rome\",\"days\":3}<|tool_call:end|><|calls|>",
            near_miss: "<|tool_calls|><|tool_call:begin|>abc<|tool_call:name|>get_weather\
                        <|tool_call:args|>{\"days\"",
        }),

        // As `tests/llama_replies/` has them.
        // Sabotage: take `wrapper.is_array()` for false in `wire`; red.
        ToolCallFormat::JsonList(wrapper) => Some(match wrapper {
            Wrapper::Apriel => Sample {
                model: "Apriel-1.5",
                prose: "Let me look.",
                call: "<tool_calls>[{\"name\": \"get_weather\", \"arguments\": \
                       {\"city\":\"Rome\",\"days\":3}}]</tool_calls>",
                near_miss: "<tool_calls>[{\"name\": \"get_weather\", \"arguments\": {\"days\"",
            },
            Wrapper::NemotronNano2 => Sample {
                model: "Nemotron-Nano-v2",
                prose: "Let me look.",
                call: "<TOOLCALL>[{\"name\": \"get_weather\", \"arguments\": \
                       {\"city\":\"Rome\",\"days\":3}}]</TOOLCALL>",
                near_miss: "<TOOLCALL>[{\"name\": \"get_weather\", \"arguments\": {\"days\"",
            },
            Wrapper::MiniMaxM1 => Sample {
                model: "MiniMax-M1",
                prose: "Let me look.",
                call: "<tool_calls>\n{\"name\": \"get_weather\", \"arguments\": \
                       {\"city\":\"Rome\",\"days\":3}}\n</tool_calls>",
                near_miss: "<tool_calls>\n{\"name\": \"get_weather\", \"arguments\": {\"days\"",
            },
            Wrapper::GigaChat3 => Sample {
                model: "GigaChat3-10B",
                prose: "Let me look.",
                call: "<|message_sep|>\n\nfunction call<|role_sep|>\n\
                       {\"name\": \"get_weather\", \"arguments\": {\"city\":\"Rome\",\"days\":3}}",
                near_miss: "<|message_sep|>\n\nfunction call<|role_sep|>\n\
                            {\"name\": \"get_weather\", \"arguments\": {\"days\"",
            },
            Wrapper::GigaChat31 => Sample {
                model: "GigaChat3.1-10B",
                prose: "Let me look.",
                call: "<|function_call|>{\"name\": \"get_weather\", \"arguments\": \
                       {\"city\":\"Rome\",\"days\":3}}",
                near_miss: "<|function_call|>{\"name\": \"get_weather\", \"arguments\": {\"days\"",
            },
        }),

        // Kimi K2, as `common/parsers/kimi-k2.cpp` reads a call.
        // Sabotage: leave the index out in `wire::kimi`; red.
        ToolCallFormat::KimiK2 => Some(Sample {
            model: "Kimi-K2-Instruct",
            prose: "<think>They want the weather.</think>Let me look.<|tool_calls_section_begin|>",
            call: "<|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>\
                   {\"city\":\"Rome\",\"days\":3}<|tool_call_end|><|tool_calls_section_end|>",
            near_miss: "<|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>\
                        {\"days\"",
        }),

        // The one that refuses. See `wire::shape` for the reason.
        ToolCallFormat::MuseGlimmer => None,
    }
}

/// Every variant of [`ToolCallFormat`], so the tests below walk all of
/// them. `sample` is the exhaustive match that makes a new one visible;
/// this list is what makes it TESTED.
const EVERY_FORMAT: [ToolCallFormat; 26] = [
    ToolCallFormat::Qwen25,
    ToolCallFormat::Llama3,
    ToolCallFormat::Mistral,
    ToolCallFormat::Qwen3Coder,
    ToolCallFormat::Glm47,
    ToolCallFormat::Ling3,
    ToolCallFormat::DeepSeekV32,
    ToolCallFormat::DeepSeekV4,
    ToolCallFormat::MiniMax,
    ToolCallFormat::MiniMaxM3,
    ToolCallFormat::GptOss,
    ToolCallFormat::Gemma4,
    ToolCallFormat::MuseGlimmer,
    ToolCallFormat::Inkling,
    ToolCallFormat::Ministral3,
    ToolCallFormat::KimiK2,
    ToolCallFormat::MistralSmall32,
    ToolCallFormat::Lfm2,
    ToolCallFormat::FunctionaryV31,
    ToolCallFormat::Solar,
    ToolCallFormat::MiniCpm5,
    ToolCallFormat::JsonList(Wrapper::Apriel),
    ToolCallFormat::JsonList(Wrapper::NemotronNano2),
    ToolCallFormat::JsonList(Wrapper::MiniMaxM1),
    ToolCallFormat::JsonList(Wrapper::GigaChat3),
    ToolCallFormat::JsonList(Wrapper::GigaChat31),
];

fn tool_defs() -> Vec<ToolDef> {
    ["get_weather", "send_mail"]
        .iter()
        .map(|name| ToolDef {
            kind: "function".to_string(),
            function: ToolFunctionDef {
                name: (*name).to_string(),
                description: None,
                parameters: Some(weather_schema()),
            },
        })
        .collect()
}

/// The headline, and the whole point of the issue this closes: for every
/// format a forced `tool_choice` is served for, the grammar accepts a
/// real call in that family's framing AND this server's own parser reads
/// that same text back as the call the schema declares. A format it is
/// not served for refuses BY NAME.
#[test]
fn every_format_either_forces_a_call_this_server_reads_back_or_refuses_by_name() {
    let schema = weather_schema();
    let offered = [
        ToolSpec {
            name: "get_weather",
            parameters: Some(&schema),
        },
        ToolSpec {
            name: "send_mail",
            parameters: Some(&schema),
        },
    ];
    let defs = tool_defs();

    for format in EVERY_FORMAT {
        let Some(sample) = sample(format) else {
            let (status, axum::Json(body)) = build_one(Forced::Any, &offered, format)
                .expect_err("this format has no root rule and must refuse");
            assert_eq!(
                status,
                axum::http::StatusCode::NOT_IMPLEMENTED,
                "{format:?}"
            );
            let message = body["error"]["message"].as_str().unwrap_or_default();
            assert!(
                message.contains(format.as_str()),
                "a refusal must name the format: {message}"
            );
            continue;
        };

        // The served model name is what picks the format when the
        // template names none; the templates of the families read by
        // upstream's own grammar always do.
        let own = match format {
            ToolCallFormat::Inkling => Some(ReasoningFormat::Inkling),
            ToolCallFormat::Ministral3 => Some(ReasoningFormat::Ministral3),
            ToolCallFormat::Ling3 => Some(ReasoningFormat::Qwen3Coder),
            ToolCallFormat::KimiK2 => Some(ReasoningFormat::KimiK2),
            _ => None,
        };
        let posture = if own.is_some()
            || matches!(
                format,
                ToolCallFormat::MistralSmall32
                    | ToolCallFormat::Lfm2
                    | ToolCallFormat::JsonList(_)
                    | ToolCallFormat::FunctionaryV31
                    | ToolCallFormat::Solar
                    | ToolCallFormat::MiniCpm5
            ) {
            OutputPosture::resolve_full(own, format, "")
        } else {
            assert_eq!(
                ToolCallFormat::infer(sample.model),
                format,
                "the sample's model name must resolve to its own format"
            );
            OutputPosture::for_model(sample.model)
        };

        let grammar = build_one(Forced::Any, &offered, format)
            .unwrap_or_else(|e| panic!("{format:?} should build a grammar: {e:?}"));

        // Written after free prose, because that is what a lazy trigger
        // is for.
        assert!(
            feed(&grammar, &[sample.prose, sample.call])
                .unwrap_or_else(|e| panic!("{format:?} should accept its own call: {e}")),
            "{format:?}: the parse must be complete once the call is written"
        );

        // The format's OWN parser -- not `parse_output`'s Hermes
        // fallback -- reads it back.
        let native = ToolCallParser::new(
            format,
            vec![ToolSchema::with_parameters("get_weather", schema.clone())],
        );
        let (_, calls) = native.parse_complete(sample.call);
        assert_eq!(calls.len(), 1, "{format:?} should read back one call");
        assert_eq!(calls[0].name, "get_weather", "{format:?}");
        // gpt-oss's are handed on as the model spaced them.
        let spelled = |arguments: &str| arguments.replace(": ", ":").replace(", ", ",");
        let read = spelled(&calls[0].arguments);
        assert_eq!(read, EXPECTED_ARGUMENTS, "{format:?}");

        // And so does the whole response path, from the served model's
        // name onward.
        let parsed = parse_output(&format!("{}{}", sample.prose, sample.call), &defs, posture);
        assert_eq!(parsed.calls.len(), 1, "{format:?} through parse_output");
        assert_eq!(parsed.calls[0].name, "get_weather", "{format:?}");
        let read = spelled(&parsed.calls[0].arguments);
        assert_eq!(read, EXPECTED_ARGUMENTS, "{format:?}");

        // A near miss is refused rather than served.
        assert!(
            feed(&grammar, &[sample.near_miss]).is_err(),
            "{format:?}: {:?} must not be a legal forced call",
            sample.near_miss
        );
    }
}

/// A forced `tool_choice` has to actually FORCE: the turn may not end
/// before a call has begun, prose may not finish it, and a named choice
/// makes every other offered tool unreachable in every format.
#[test]
fn a_forced_choice_constrains_every_format_it_is_served_for() {
    let schema = weather_schema();
    let offered = [
        ToolSpec {
            name: "get_weather",
            parameters: Some(&schema),
        },
        ToolSpec {
            name: "send_mail",
            parameters: Some(&schema),
        },
    ];

    for format in EVERY_FORMAT {
        let Some(sample) = sample(format) else {
            continue;
        };

        let any = build_one(Forced::Any, &offered, format).expect("a grammar");
        // These scan the prose themselves.
        let eager = matches!(
            format,
            ToolCallFormat::Qwen3Coder | ToolCallFormat::GptOss | ToolCallFormat::Gemma4
        );
        assert_eq!(any.is_awaiting_trigger(), !eager, "{format:?}");
        assert!(!any.allows_eog(), "{format:?}: nothing has been called yet");
        let mut prose = (*any).clone();
        // A forced gpt-oss or Gemma 4 turn has no text but its thought.
        let text = match format {
            ToolCallFormat::GptOss | ToolCallFormat::Gemma4 => sample.prose,
            _ => "I do not think a tool is needed here.",
        };
        prose
            .accept_token(0, text.as_bytes())
            .expect("prose before the trigger is free");
        assert!(
            !prose.allows_eog(),
            "{format:?}: prose must not be allowed to finish a forced turn"
        );

        // The same grammar with the union narrowed to the OTHER tool:
        // the sample call must now be unreachable.
        let named = build_one(Forced::Named("send_mail"), &offered, format).expect("a grammar");
        assert!(
            feed(&named, &[sample.call]).is_err(),
            "{format:?}: a named tool_choice must make every other tool unreachable"
        );
    }
}

/// An argument whose value is written as bare text is typed from the
/// tool's own schema, so a property the schema does not type is refused
/// rather than guessed at. `parse_loose` would decide `018956` is a
/// number, and a forced call may not be built on a guess.
#[test]
fn an_element_format_refuses_an_argument_it_cannot_type() {
    let untyped = serde_json::json!({
        "type": "object",
        "properties": {"city": {"description": "where"}},
        "required": ["city"],
    });
    let offered = [ToolSpec {
        name: "get_weather",
        parameters: Some(&untyped),
    }];
    // Qwen3-Coder's takes any text there, as llama.cpp's does.
    for format in [
        ToolCallFormat::Glm47,
        ToolCallFormat::Ling3,
        ToolCallFormat::MiniMax,
    ] {
        let (status, axum::Json(body)) = build_one(Forced::Any, &offered, format)
            .expect_err("an untyped argument has no value rule");
        assert_eq!(status, axum::http::StatusCode::BAD_REQUEST, "{format:?}");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("city"),
            "the refusal must name the argument: {body}"
        );
    }
}

/// A declared `enum` of strings is written as its members, not as JSON:
/// a quoted `"celsius"` would reach the tool WITH its quotes, because
/// `convert_declared` hands a declared string over verbatim.
#[test]
fn an_enum_argument_is_written_as_its_member_and_not_as_json() {
    let schema = serde_json::json!({
        "type": "object",
        "properties": {"unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
        "required": ["unit"],
    });
    let offered = [ToolSpec {
        name: "get_weather",
        parameters: Some(&schema),
    }];
    let grammar = build_one(Forced::Any, &offered, ToolCallFormat::MiniMax).expect("a grammar");
    let call = "<minimax:tool_call><invoke name=\"get_weather\">\
                <parameter name=\"unit\">celsius</parameter>\
                </invoke></minimax:tool_call>";
    assert!(feed(&grammar, &[call]).expect("the member is legal"));
    assert!(
        feed(
            &grammar,
            &["<minimax:tool_call><invoke name=\"get_weather\">\
               <parameter name=\"unit\">kelvin"]
        )
        .is_err(),
        "a member the enum does not list must be unreachable"
    );

    let parser = ToolCallParser::new(
        ToolCallFormat::MiniMax,
        vec![ToolSchema::with_parameters("get_weather", schema)],
    );
    let (_, calls) = parser.parse_complete(call);
    assert_eq!(calls[0].arguments, r#"{"unit":"celsius"}"#);
}

/// A value may contain anything but the tag that ends it -- which is the
/// difference between forcing a call a coding agent can make and one it
/// cannot, because its arguments are whole files.
#[test]
fn an_argument_may_hold_markup_that_is_not_its_closing_tag() {
    let schema = serde_json::json!({
        "type": "object",
        "properties": {"patch": {"type": "string"}},
        "required": ["patch"],
    });
    let offered = [ToolSpec {
        name: "write_file",
        parameters: Some(&schema),
    }];
    let grammar = build_one(Forced::Any, &offered, ToolCallFormat::Qwen3Coder).expect("a grammar");
    let call = "<tool_call>\n<function=write_file>\n<parameter=patch>\n\
                <html><body>a < b && c > d</parameter></tool_call></html>\n\
                </parameter>\n</function>\n</tool_call>";
    assert!(feed(&grammar, &[call]).expect("markup is legal in a value"));

    let parser = ToolCallParser::new(
        ToolCallFormat::Qwen3Coder,
        vec![ToolSchema::with_parameters("write_file", schema)],
    );
    let (_, calls) = parser.parse_complete(call);
    assert_eq!(
        calls[0].arguments,
        r#"{"patch":"<html><body>a < b && c > d</parameter></tool_call></html>"}"#
    );
}

/// The grammar lets a JSON-valued argument sit on its own line, because
/// that is where a template's layout puts it -- so the reader has to
/// tolerate the same whitespace the writer allows.
///
/// DeepSeek is the format that proves it: its values are handed over
/// with `TrimStyle::None`, because a declared STRING's spaces are the
/// model's. A declared integer's are not, and `"\n3\n".parse::<i64>()`
/// fails, so before `convert_declared` trimmed them a `3` written the
/// way the template writes it arrived at the tool as the string
/// `"\n3\n"` for a property the schema calls an integer.
#[test]
fn a_json_argument_may_sit_on_its_own_line_and_still_arrive_typed() {
    let schema = weather_schema();
    let offered = [ToolSpec {
        name: "get_weather",
        parameters: Some(&schema),
    }];
    let grammar = build_one(Forced::Any, &offered, ToolCallFormat::DeepSeekV32).expect("a grammar");
    let call = "<｜DSML｜function_calls><｜DSML｜invoke name=\"get_weather\">\
                <｜DSML｜parameter name=\"city\">Rome</｜DSML｜parameter>\
                <｜DSML｜parameter name=\"days\">\n3\n</｜DSML｜parameter>\
                </｜DSML｜invoke></｜DSML｜function_calls>";
    assert!(feed(&grammar, &[call]).expect("a newline around a JSON value is legal"));

    let parser = ToolCallParser::new(
        ToolCallFormat::DeepSeekV32,
        vec![ToolSchema::with_parameters("get_weather", schema)],
    );
    let (_, calls) = parser.parse_complete(call);
    assert_eq!(calls[0].arguments, EXPECTED_ARGUMENTS);
}

/// Gemma 4 under both choices. `checked_in_grammars_match_libllama`
/// holds the rest to the pin; here is what its requests do not reach:
/// keys that are no identifiers, the order of keys that differ in case,
/// nesting through a cycle, and a schema upstream cannot read.
///
/// Sabotage: sort the properties by their bytes; write every key bare;
/// read a list of types as its first; red.
#[test]
fn a_gemma_call_is_held_to_the_shape_of_its_arguments() {
    let calls = |schema: &serde_json::Value| {
        let offered = [ToolSpec {
            name: "f",
            parameters: Some(schema),
        }];
        let grammar = build_one(Forced::Any, &offered, ToolCallFormat::Gemma4).expect("a grammar");
        assert!(!grammar.is_lazy() && !grammar.allows_eog());
        move |args: &str| {
            let call = format!("<|tool_call>call:f{{{args}}}<tool_call|>");
            let thought = ["<|channel>thought\nHm.<channel|>", "<|channel>thought\nHm."];
            for before in thought {
                assert_eq!(
                    feed(&grammar, &[before, &call]).unwrap_or(false),
                    feed(&grammar, &[&call]).unwrap_or(false)
                );
            }
            feed(&grammar, &[&call]).unwrap_or(false)
        }
    };
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "B": {"type": "integer"},
            "a": {"type": "string"},
            "c d": {"type": "string"},
            "e:f": {"type": "string"},
        },
        "required": ["a", "B"],
    });
    let takes = calls(&schema);
    assert!(takes("a:1,B:2"));
    assert!(!takes("B:2,a:1"));
    assert!(!takes("a:1"));
    assert!(!takes("a:1,B:2,"));
    assert!(!takes("a:1,B:2,z:3"));
    assert!(!takes("\"a\":1,B:2"));
    assert!(takes("a:<|\"|>x <tool_call|> y<|\"|>,B:2"));
    for key in ["c d", "<|\"|>c d<|\"|>", "'c d'", "\"c d\""] {
        assert!(takes(&format!("a:1,B:2,{key}:3")), "{key}");
    }
    assert!(!takes("a:1,B:2,e:f:3"));
    assert!(takes("a:1,B:2,'e:f':3"));

    let tree = serde_json::json!({
        "type": "object",
        "properties": {"tree": {"$ref": "#/$defs/n"}},
        "required": ["tree"],
        "$defs": {"n": {
            "type": "object",
            "properties": {"kids": {"type": "array", "items": {"$ref": "#/$defs/n"}}, "v": {}},
            "required": ["v"],
        }},
    });
    let takes = calls(&tree);
    assert!(takes("tree:{kids:[{v:1},{kids:[],v:2}],v:3}"));
    assert!(!takes("tree:{kids:[{v:1},{kids:[]}],v:3}"));
    assert!(!takes("tree:3"));

    let either = serde_json::json!({
        "type": "object",
        "properties": {"a": {
            "type": ["object", "array"],
            "properties": {"b": {"type": "string"}},
            "required": ["b"],
            "items": {"type": "string"},
        }},
        "required": ["a"],
    });
    let takes = calls(&either);
    assert!(takes("a:{b:1}") && takes("a:[1,2]"));
    assert!(!takes("a:{c:1}") && !takes("a:1"));

    for schema in [
        serde_json::json!({"type": "object", "properties": {"a": {"type": "banana"}}}),
        serde_json::json!({"type": "object", "properties": {"a": {"$ref": "#/nope"}}}),
        serde_json::json!({"type": "object", "properties": {"a": false}}),
    ] {
        let takes = calls(&schema);
        assert!(takes("anything:[1,{b:null}]") && takes(""), "{schema}");
        assert!(!takes("1"));
    }
}

/// With `parallel_tool_calls` more calls may follow the first.
#[test]
fn a_gemma_turn_holds_one_call_unless_parallel() {
    let offered = [ToolSpec {
        name: "ping",
        parameters: None,
    }];
    let call = "<|tool_call>call:ping{}<tool_call|>";
    for parallel in [false, true] {
        for forced in [false, true] {
            let turn = Turn {
                forced,
                parallel,
                bare_invoke: false,
                framing: None,
            };
            let grammar = compile(&offered, ToolCallFormat::Gemma4, turn)
                .and_then(|compiled| compiled.start(gemma::PROMPT))
                .expect("a grammar");
            let whole = |pieces: &[&str]| feed(&grammar, pieces).unwrap_or(false);
            assert!(whole(&[call]));
            assert_eq!(whole(&[call, call]), parallel);
            assert_eq!(whole(&["Let me look. ", call]), !forced);
            assert!(!whole(&[call, "Done."]));
        }
    }
}

/// An M3 value is bare text between two elements, and
/// `m3_scan_elements` re-reads it as STRUCTURE from any occurrence of
/// the namespace prefix -- not just from the tag that closes this
/// argument. So the prefix is what a value may not contain.
#[test]
fn an_m3_value_may_not_contain_the_namespace_that_starts_every_tag() {
    let schema = serde_json::json!({
        "type": "object",
        "properties": {"patch": {"type": "string"}},
        "required": ["patch"],
    });
    let offered = [ToolSpec {
        name: "write_file",
        parameters: Some(&schema),
    }];
    let grammar = build_one(Forced::Any, &offered, ToolCallFormat::MiniMaxM3).expect("a grammar");

    let call = "]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"write_file\">\
                ]<]minimax[>[<patch><html>a < b</html> and ]<]minimax[ too\
                ]<]minimax[>[</patch>]<]minimax[>[</invoke>]<]minimax[>[</tool_call>";
    assert!(feed(&grammar, &[call]).expect("markup that is not a tag is legal"));

    let parser = ToolCallParser::new(
        ToolCallFormat::MiniMaxM3,
        vec![ToolSchema::with_parameters("write_file", schema)],
    );
    let (_, calls) = parser.parse_complete(call);
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0].arguments,
        r#"{"patch":"<html>a < b</html> and ]<]minimax[ too"}"#
    );

    // The namespace prefix is legal at the value's END, because that is
    // how its own closing tag begins -- so the text that must be
    // unreachable is a tag that is NOT this argument's closer.
    for opens_a_tag in [
        "]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"write_file\">\
         ]<]minimax[>[<patch>a]<]minimax[>[<x",
        "]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"write_file\">\
         ]<]minimax[>[<patch>a]<]minimax[>[</other>",
    ] {
        assert!(
            feed(&grammar, &[opens_a_tag]).is_err(),
            "a value that opens a tag of its own would be read back as structure"
        );
    }
}

/// gpt-oss under both choices, from where its prompt ends: the thought
/// and a preamble are free, and a call may name its function in the role
/// or in the channel, on either channel, with or without the hint.
///
/// Sabotage: leave one of the two channels out of `harmony::CHANNELS`, or
/// do not feed the prompt in `Compiled::start`; red.
#[test]
fn a_harmony_call_is_held_to_its_schema_wherever_its_header_names_it() {
    let schema = weather_schema();
    let offered = [ToolSpec {
        name: "get_weather",
        parameters: Some(&schema),
    }];
    let forced = build_one(Forced::Any, &offered, ToolCallFormat::GptOss).expect("a grammar");
    let auto = compile(
        &offered,
        ToolCallFormat::GptOss,
        Turn {
            forced: false,
            parallel: true,
            bare_invoke: false,
            framing: None,
        },
    )
    .and_then(|compiled| compiled.start(harmony::PROMPT))
    .expect("a grammar");
    let thought = "<|channel|>analysis<|message|>Weather, to=functions.x?<|end|><|start|>assistant";
    let preamble = "<|channel|>commentary<|message|>I look.<|end|><|start|>assistant";
    let answer = "<|channel|>final<|message|>It is sunny.";
    for (grammar, is_forced) in [(&forced, true), (&auto, false)] {
        assert!(!grammar.is_lazy());
        assert_eq!(grammar.allows_eog(), !is_forced);
        let whole = |pieces: &[&str]| feed(grammar, pieces).unwrap_or(false);
        assert_eq!(whole(&[thought, answer]), !is_forced);
        assert!(!whole(&[thought]) || !is_forced);
        for hint in ["", " json", " <|constrain|>json"] {
            for channel in harmony::CHANNELS {
                let to = "to=functions.get_weather";
                for header in [
                    format!(" {to}<|channel|>{channel}{hint}<|message|>"),
                    format!("<|channel|>{channel} {to}{hint}<|message|>"),
                ] {
                    let args = "{\"city\": \"Rome\", \"days\": 3}";
                    assert!(whole(&[&header, args]), "{header}");
                    assert!(whole(&[thought, preamble, &header, args]), "{header}");
                    assert!(!whole(&[&header, "{\"city\": \"Rome\""]));
                    assert!(feed(grammar, &[&header, "{\"days\""]).is_err());
                    assert!(feed(grammar, &[&header, args, "<|start|>"]).is_err());
                }
            }
        }
        assert!(feed(grammar, &[thought, " to=functions.delete"]).is_err());
    }
}

/// A continued reply that is too much work for the grammar is refused for
/// that, and not as one that no call can follow.
///
/// Sabotage: leave `TooManyStacks` out of `Compiled::start`; red.
#[test]
fn a_continued_reply_over_the_limit_names_the_limit() {
    let words: Vec<String> = (0..100_000)
        .map(|i| format!("{}{i}", "a".repeat(40)))
        .collect();
    let schema = serde_json::json!({
        "type": "object",
        "properties": {"word": {"enum": words}},
        "required": ["word"],
    });
    let offered = [ToolSpec {
        name: "say",
        parameters: Some(&schema),
    }];
    let start = |word: &str| {
        let call = "<|channel|>commentary to=functions.say<|message|>{\"word\": \"";
        super::build(
            crate::off_worker::OffWorker::TEST,
            Forced::Any,
            &offered,
            ToolCallFormat::GptOss,
            None,
            false,
            &format!("{}{call}{word}", harmony::PROMPT),
        )
        .map_err(|(status, body)| (status, body.0["error"]["message"].to_string()))
    };
    start("aa").expect("the call can go on");
    let (status, why) = start(&"a".repeat(40)).expect_err("each letter keeps 100,000 ways open");
    assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
    assert!(why.contains("too many ways open"), "{why}");
    let (_, why) = start("b").expect_err("no word starts so");
    assert!(
        why.contains("no tool call of this request can follow"),
        "{why}"
    );
}

/// A client runs what it is sent, so a call to a tool the request did not
/// offer reaches it on no route. llama.cpp's Inkling and LFM2 parsers
/// return one, and so do these.
///
/// Sabotage: in `ToolCallParser::allowed`, drop nothing; red. Leave the
/// index of the next call as it was; red.
#[test]
fn a_call_to_a_tool_that_was_not_offered_is_not_streamed() {
    for format in EVERY_FORMAT {
        let Some(sample) = sample(format) else {
            continue;
        };
        if matches!(format, ToolCallFormat::Inkling | ToolCallFormat::Lfm2) {
            continue;
        }
        let tool = ToolSchema::with_parameters("send_mail", weather_schema());
        let other = sample.call.replace("get_weather", "send_mail");
        let mut parser = ToolCallParser::new(format, vec![tool]);
        let mut events = Vec::new();
        for piece in sample.call.split_inclusive(' ') {
            events.extend(parser.push(piece));
        }
        // gpt-oss ends its turn with the call, Ministral 3 reads nothing
        // after such a one, and the others have no marker that ends one.
        let one = matches!(
            format,
            ToolCallFormat::GptOss
                | ToolCallFormat::JsonList(Wrapper::GigaChat3 | Wrapper::GigaChat31)
                | ToolCallFormat::Ministral3
                | ToolCallFormat::Llama3
                | ToolCallFormat::Mistral
        );
        if !one {
            events.extend(parser.push(&other));
        }
        events.extend(parser.finish());
        let calls: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                ToolCallEvent::CallStart { index, name, .. } => Some((*index, name.as_str())),
                _ => None,
            })
            .collect();
        let want: &[(usize, &str)] = if one { &[] } else { &[(0, "send_mail")] };
        assert_eq!(calls, want, "{format:?}");
    }
}
