//! One call per format, as its own template writes it.

use crate::policy::parser::json_list::Wrapper;
use crate::policy::parser::ToolCallFormat;

/// One format's canonical call.
pub(super) struct Sample {
    /// A served-model name that [`ToolCallFormat::infer`] resolves to
    /// this format, so the test walks the same path a request does.
    /// Inkling's is named by its template alone, and its name here is
    /// only a label.
    pub(super) model: &'static str,
    /// What a real turn of this family writes before the call.
    ///
    /// A lazy trigger exists so the model may talk first, and for a
    /// family whose reasoning block is opened by the PROMPT that talk
    /// ends the way the checkpoint ends it. MiniMax-M2 is the one that
    /// has to say so: its reasoning is always-open and it declares no
    /// tool marker that closes it, so a call written before `</think>`
    /// is thinking as far as this server is concerned -- for a forced
    /// call exactly as for an unforced one.
    pub(super) prose: &'static str,
    /// A complete `get_weather` call, written the way this family's own
    /// template writes one.
    pub(super) call: &'static str,
    /// A call that is nearly right -- a required argument dropped, or a
    /// tool that was never offered -- and must be refused.
    pub(super) near_miss: &'static str,
}

/// The formats, and what a forced call in each looks like.
///
/// Exhaustive with no `_` arm: a new wire format has to be given a
/// sample here, or declared unforceable, before this compiles.
pub(super) fn sample(format: ToolCallFormat) -> Option<Sample> {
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
        ToolCallFormat::K2Horizon => Some(Sample {
            model: "K2-Horizon",
            prose: "Let me look that up.",
            call: "<ifm|tool_calls>\n<ifm|tool_call>get_weather\n\
                   <ifm|arg_key>city</ifm|arg_key><ifm|arg_value>Rome</ifm|arg_value>\n\
                   <ifm|arg_key>days</ifm|arg_key><ifm|arg_value>3</ifm|arg_value>\n\
                   </ifm|tool_call>\n</ifm|tool_calls>",
            near_miss: "<ifm|tool_calls>\n<ifm|tool_call>get_weather\n<ifm|arg_key>days<",
        }),
        ToolCallFormat::SeedOss => Some(Sample {
            model: "Seed-OSS",
            prose: "Let me look that up.",
            call: "<seed:tool_call>\n<function=get_weather>\n<parameter=city>Rome</parameter>\n\
                   <parameter=days>3</parameter>\n</function>\n</seed:tool_call>",
            near_miss: "<seed:tool_call>\n<function=get_weather>\n<parameter=days",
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
        ToolCallFormat::FunctionaryV32 => Some(Sample {
            model: "Functionary-v3.2",
            prose: "all\nLet me look.",
            call: ">>>get_weather\n{\"city\":\"Rome\",\"days\":3}",
            near_miss: "all\nLet me look.>>>get_weather\n{\"days\"",
        }),
        ToolCallFormat::Olala => Some(Sample {
            model: "Olala",
            prose: "Hm.<|channel_end|>",
            call: "<|channel_start|>tools<|content|><toolcalls><call id=\"a\">\
                   <name>get_weather</name><arguments>{\"city\":\"Rome\",\"days\":3}</arguments>\
                   </call></toolcalls><|channel_end|>",
            near_miss:
                "Hm.<|channel_end|><|channel_start|>tools<|content|><toolcalls><call id=\"a\">\
                        <name>get_weather</name><arguments>{\"days\"",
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
            Wrapper::Apertus | Wrapper::Apertus15 => Sample {
                model: "Apertus-8B",
                prose: "Let me look.",
                call: "<|tools_prefix|>[{\"get_weather\": {\"city\":\"Rome\",\"days\":3}}]\
                       <|tools_suffix|>",
                near_miss: "<|tools_prefix|>[{\"get_weather\": {\"days\"",
            },
            Wrapper::Cohere => Sample {
                model: "North-Mini-Code",
                prose: "Let me look.",
                call: "<|START_ACTION|>[\n    {\"tool_call_id\": \"0\", \"tool_name\": \"get_weather\", \
                       \"parameters\": {\"city\":\"Rome\",\"days\":3}}\n]<|END_ACTION|>",
                near_miss: "<|START_ACTION|>[{\"tool_call_id\": \"0\", \"tool_name\": \"get_weather\", \
                            \"parameters\": {\"days\"",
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

        ToolCallFormat::MuseGlimmer => Some(Sample {
            model: "Muse-Glimmer-1.5",
            prose: " to=self<|message|>Hm.<|eom|>",
            call: "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n\
                   <atem:invoke name=\"get_weather\">\n\
                   <atem:parameter name=\"city\">Rome</atem:parameter>\n\
                   <atem:parameter name=\"days\">3</atem:parameter>\n\
                   </atem:invoke>\n</atem:function_calls>",
            near_miss: " to=self<|message|>Hm.<|eom|><|start|>assistant to=get_weather<|message|>\
                        <atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
                        <atem:parameter name=\"days\">x",
        }),
    }
}
