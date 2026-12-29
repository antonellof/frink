//! The switches that turn thinking on and off.

use super::*;

/// The direction that had no wire path at all before: every request
/// rendered in thinking mode because only the ON branch existed.
#[test]
fn a_request_can_turn_thinking_off() {
    let template = graded_template();
    // `none` sets what llama-server sets, `enable_thinking` alone
    // (#715: MiniMax-M3 reads `thinking_mode`, and at the pin stays
    // in its own default under `none`); `off` and the DeepSeek
    // wire's switch broadcast frink's whole off state.
    for (field, value, thinking_mode) in [
        ("reasoning_effort", serde_json::json!("none"), None),
        (
            "reasoning_effort",
            serde_json::json!("off"),
            Some("disabled"),
        ),
        (
            "thinking",
            serde_json::json!({"type": "disabled"}),
            Some("disabled"),
        ),
    ] {
        let mut body = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
        });
        body[field] = value;
        let kwargs = chat_request(body)
            .resolve_template_kwargs(&template)
            .unwrap();
        assert_eq!(kwargs["enable_thinking"], serde_json::json!(false));
        assert_eq!(
            kwargs.get("thinking_mode").and_then(|v| v.as_str()),
            thinking_mode,
            "{field}"
        );
        // And `none` must not have been rounded onto a real gear on
        // the way: "do not think" is not "think a little".
        assert!(!kwargs.contains_key("reasoning_effort"));
    }
}

/// The switch is what the caller reached for last; the gear is what
/// they would have used had thinking been on.
#[test]
fn a_disabled_switch_beats_an_effort_in_the_same_request() {
    let template = graded_template();
    let kwargs = chat_request(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "high",
        "thinking": {"type": "disabled"},
    }))
    .resolve_template_kwargs(&template)
    .unwrap();
    assert_eq!(kwargs["enable_thinking"], serde_json::json!(false));
    assert!(!kwargs.contains_key("reasoning_effort"));
}

/// Read as "on", a misspelled switch silently serves the opposite
/// of what was asked for.
#[test]
fn an_unrecognized_thinking_switch_is_refused_rather_than_read_as_on() {
    let req = chat_request(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "disable"},
    }));
    let (status, _) = req
        .validate_supported_fields(crate::off_worker::OffWorker::TEST)
        .expect_err("rejected");
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

/// A caller who steered the template themselves has said what they
/// want; merging a protocol default in would let it contradict them.
#[test]
fn an_explicit_template_kwarg_stands_the_protocol_knobs_down() {
    let template = graded_template();
    let kwargs = chat_request(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": true},
    }))
    .resolve_template_kwargs(&template)
    .unwrap();
    assert_eq!(kwargs["enable_thinking"], serde_json::json!(true));
}

/// An effort reaches the template as sent, as llama-server passes
/// it: one the template does not grade is the template's to refuse,
/// never rounded onto a level it does (#677).
#[test]
fn an_effort_reaches_the_template_as_sent() {
    let template = graded_template();
    let top_level = chat_request(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "minimal",
    }));
    // A kwarg `none` is a value like any other (Cohere2MoE reads it
    // to turn reasoning off); only the top-level field means "off".
    let kwarg = chat_request(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": {"reasoning_effort": "none"},
    }));
    for (req, sent) in [(top_level, "minimal"), (kwarg, "none")] {
        let kwargs = req.resolve_template_kwargs(&template).unwrap();
        assert_eq!(kwargs["reasoning_effort"], serde_json::json!(sent));
        assert!(prompt_from_messages(&req.messages, &template, &[], kwargs).is_err());
    }

    // An empty effort is no effort, as upstream.
    let req = chat_request(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "",
    }));
    assert!(!req
        .resolve_template_kwargs(&template)
        .unwrap()
        .contains_key("reasoning_effort"));
}

#[test]
fn server_kwargs_fill_what_a_request_leaves_out_and_lose_to_what_it_sets() {
    let template = defaulted(serde_json::json!({"a": 1, "b": 2}));
    let kwargs = kwargs_for(
        &template,
        serde_json::json!({"chat_template_kwargs": {"b": 3}}),
    );
    assert_eq!(kwargs["a"], serde_json::json!(1));
    assert_eq!(kwargs["b"], serde_json::json!(3));
}

/// A default is not the caller speaking. If it counted, one operator
/// flag would make every request look explicitly steered, and a
/// client's own `reasoning_effort` would be dropped without a word.
#[test]
fn a_server_default_does_not_silence_a_requests_top_level_knobs() {
    let template = defaulted(serde_json::json!({"enable_thinking": true}));
    let kwargs = kwargs_for(&template, serde_json::json!({"reasoning_effort": "high"}));
    assert_eq!(kwargs["reasoning_effort"], serde_json::json!("high"));
    assert_eq!(kwargs["enable_thinking"], serde_json::json!(true));
}

/// As in llama.cpp's `oaicompat_chat_params_parse`: the request's
/// top-level field goes on after the command line's defaults.
#[test]
fn a_requests_effort_beats_a_server_default_effort() {
    let template = defaulted(serde_json::json!({"reasoning_effort": "low"}));
    let kwargs = kwargs_for(&template, serde_json::json!({"reasoning_effort": "high"}));
    assert_eq!(kwargs["reasoning_effort"], serde_json::json!("high"));
}

#[test]
fn turning_thinking_off_clears_a_server_default_effort() {
    let template = defaulted(serde_json::json!({"reasoning_effort": "high"}));
    let kwargs = kwargs_for(&template, serde_json::json!({"reasoning_effort": "none"}));
    assert_eq!(kwargs["enable_thinking"], serde_json::json!(false));
    assert!(!kwargs.contains_key("reasoning_effort"), "{kwargs:?}");
}

/// llama.cpp applies the top-level field after merging
/// `chat_template_kwargs` (`server-common.cpp:1497-1505`), so it
/// wins, a kwargs switch beside it included (#678).
#[test]
fn the_top_level_reasoning_effort_wins_over_chat_template_kwargs() {
    let template = graded_template();
    let kwargs = kwargs_for(
        &template,
        serde_json::json!({
            "reasoning_effort": "low",
            "chat_template_kwargs": {"reasoning_effort": "high"},
        }),
    );
    assert_eq!(kwargs["reasoning_effort"], serde_json::json!("low"));
    let kwargs = kwargs_for(
        &template,
        serde_json::json!({
            "reasoning_effort": "high",
            "chat_template_kwargs": {"enable_thinking": true},
        }),
    );
    assert_eq!(kwargs["reasoning_effort"], serde_json::json!("high"));
    assert_eq!(kwargs["enable_thinking"], serde_json::json!(true));
}

/// `none` at the top level after a kwargs effort: the effort is
/// erased and thinking goes off (`server-common.cpp:1499-1501`).
#[test]
fn a_top_level_none_clears_a_kwargs_effort_and_turns_thinking_off() {
    let template = graded_template();
    let kwargs = kwargs_for(
        &template,
        serde_json::json!({
            "reasoning_effort": "none",
            "chat_template_kwargs": {"reasoning_effort": "high"},
        }),
    );
    assert!(!kwargs.contains_key("reasoning_effort"), "{kwargs:?}");
    assert_eq!(kwargs["enable_thinking"], serde_json::json!(false));
}

/// #715: a template that lists `none` as a level gets it, with
/// thinking off, as llama-server passes it
/// (`server-common.cpp:1657-1664`); the graded one above, which
/// raises on `none`, does not. And the `none` gear `/v1/models`
/// advertises, sent as `chat_template_kwargs` the way Studio and
/// `/think` send it, renders what the top-level field renders.
#[test]
fn a_top_level_none_reaches_a_template_that_lists_it() {
    const LISTS_NONE: &str = "{% if reasoning_effort %}R:{{ reasoning_effort }}|{% endif %}\
             {% if enable_thinking %}THINK|{% endif %}{{ messages[0].content }}";
    let template = chat_template::PromptTemplate::from_gguf_metadata(
        Some(LISTS_NONE),
        Some("qwen3"),
        false,
        true,
        None,
        None,
    );
    assert!(template.lists_effort(crate::policy::effort::Effort::None));
    assert!(!graded_template().lists_effort(crate::policy::effort::Effort::None));

    let render = |kwargs| {
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: Some(MessageContent::Text("hi".to_string())),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }];
        prompt_from_messages(&messages, &template, &[], kwargs)
            .expect("renders")
            .text()
            .to_string()
    };
    let top_level = kwargs_for(&template, serde_json::json!({"reasoning_effort": "none"}));
    assert_eq!(top_level["reasoning_effort"], serde_json::json!("none"));
    assert_eq!(top_level["enable_thinking"], serde_json::json!(false));
    assert_eq!(render(top_level), "R:none|hi");

    let gears = template.think_gears(false);
    assert!(gears.supported.iter().any(|g| g == "none"), "{gears:?}");
    let gear = serde_json::Value::Object(gears.kwargs_for("none").unwrap().clone());
    let via_gear = kwargs_for(&template, serde_json::json!({"chat_template_kwargs": gear}));
    assert_eq!(render(via_gear), "R:none|hi");

    // `off` is frink's state name, not llama.cpp's level: it still
    // drops the effort.
    let off = kwargs_for(&template, serde_json::json!({"reasoning_effort": "off"}));
    assert!(!off.contains_key("reasoning_effort"), "{off:?}");
}

/// Studio's think-level control (#675) sends a gear's advertised
/// `reasoning_effort_kwargs` as `chat_template_kwargs` and no
/// top-level field; each still renders as the gear it names.
#[test]
fn a_gear_sent_as_chat_template_kwargs_alone_still_selects() {
    let template = graded_template();
    let render = |extra: serde_json::Value| {
        let kwargs = kwargs_for(&template, extra);
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: Some(MessageContent::Text("hi".to_string())),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }];
        prompt_from_messages(&messages, &template, &[], kwargs)
            .expect("renders")
            .text()
            .to_string()
    };
    assert_eq!(
        render(serde_json::json!({
            "chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "high"},
        })),
        "E:high|THINK|hi"
    );
    assert_eq!(
        render(serde_json::json!({
            "chat_template_kwargs": {"enable_thinking": false, "thinking_mode": "disabled"},
        })),
        "hi"
    );
}

/// llama.cpp refuses a string `enable_thinking` with this message
/// (`server-common.cpp:1487-1495`); a boolean passes, and so does
/// any other type, which llama.cpp hands the template unread.
#[test]
fn a_string_enable_thinking_is_refused_as_llama_cpp_refuses_it() {
    let validate = |value: serde_json::Value| {
        chat_request(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": value},
        }))
        .validate_supported_fields(crate::off_worker::OffWorker::TEST)
    };
    for string in ["false", "true", ""] {
        let (status, Json(body)) = validate(serde_json::json!(string)).expect_err("refused");
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            body["error"]["message"],
            "invalid type for \"enable_thinking\" (expected boolean, got string)"
        );
    }
    for passes in [
        serde_json::json!(false),
        serde_json::json!(true),
        serde_json::json!(1),
    ] {
        assert!(validate(passes.clone()).is_ok(), "{passes}");
    }
}

/// `reasoning_format` reaches the posture: `none` keeps the thought
/// in `content`, behind the block the prompt opened; the three
/// splitting names split; an unknown name is a 400-shaped serde
/// error with llama.cpp's message.
#[test]
fn reasoning_format_none_leaves_the_thought_in_content() {
    let read = |format: Option<&str>, prompt: &str, text: &str| {
        let mut body = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
        });
        if let Some(format) = format {
            body["reasoning_format"] = serde_json::json!(format);
        }
        let req = chat_request(body);
        let posture = req.output_posture(
            Some(crate::policy::parser::ReasoningFormat::Think),
            crate::policy::parser::ToolCallFormat::Qwen25,
            prompt,
        );
        output::parse_output(text, &[], posture)
    };
    let text = "<think>\nhmm\n</think>\n\nanswer";
    let kept = read(Some("none"), "<|im_start|>assistant\n", text);
    assert_eq!(kept.reasoning, None);
    assert_eq!(kept.content, text);
    let opened = read(
        Some("none"),
        "<|im_start|>assistant\n<think>\n",
        "hmm\n</think>\nok",
    );
    assert_eq!(opened.content, "<think>\nhmm\n</think>\nok");
    for split in [
        None,
        Some("auto"),
        Some("deepseek"),
        Some("deepseek-legacy"),
    ] {
        let parsed = read(split, "<|im_start|>assistant\n", text);
        assert_eq!(parsed.reasoning.as_deref(), Some("hmm"), "{split:?}");
        assert_eq!(parsed.content, "answer", "{split:?}");
    }
    let Err(err) = serde_json::from_value::<ChatCompletionRequest>(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_format": "qwen3",
    })) else {
        panic!("an unknown reasoning_format must not deserialize");
    };
    assert!(
        err.to_string().contains("Unknown reasoning format: qwen3"),
        "{err}"
    );
}

/// The stream reads `none` the same way: the opener the prompt left
/// goes out first, as content, and no chunk carries reasoning.
#[test]
fn a_streamed_reasoning_format_none_sends_the_thought_as_content() {
    let req = chat_request(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_format": "none",
    }));
    let posture = req.output_posture(
        Some(crate::policy::parser::ReasoningFormat::Think),
        crate::policy::parser::ToolCallFormat::Qwen25,
        "<|im_start|>assistant\n<think>\n",
    );
    let mut emitter = crate::chat_stream_choice::ChoiceEmitter::new(&posture, &[]);
    let mut content = String::new();
    for chunk in ["hmm", "\n</thi", "nk>\nok"] {
        let delta = emitter.push(chunk);
        assert!(delta.reasoning.is_empty(), "{chunk:?}");
        content.push_str(&delta.content);
    }
    content.push_str(&emitter.flush().content);
    assert_eq!(content, "<think>\nhmm\n</think>\nok");
}

/// `none` on a channel grammar is refused by name before rendering,
/// rather than served split.
#[test]
fn reasoning_format_none_on_a_channel_grammar_is_refused() {
    let harmony = chat_template::PromptTemplate::plain();
    let req = chat_request(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_format": "none",
    }));
    let Err((status, Json(body))) = req.generation_params_for_template(
        crate::off_worker::OffWorker::TEST,
        &harmony,
        "gpt-oss-20b",
        "",
        crate::sampling_knobs::SamplerModel::absent(),
        crate::api_keys::PriorityCap::NONE,
    ) else {
        panic!("harmony has no marker pair to keep in content");
    };
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("gpt_oss"),
        "{body}"
    );
}

/// Offering tools changes nothing about thinking, and a request's own
/// `enable_thinking` reaches the template alone, as in llama-server:
/// no `thinking_mode` is added beside it (#515).
#[test]
fn offering_tools_leaves_thinking_as_llama_cpp_leaves_it() {
    let template = graded_template();
    let kwargs = |body: serde_json::Value| {
        chat_request(body)
            .resolve_template_kwargs(&template)
            .unwrap()
    };
    let quiet = kwargs(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
    }));
    let with_tools = kwargs(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "get_weather"}}],
    }));
    assert!(
        !with_tools.contains_key("enable_thinking"),
        "{with_tools:?}"
    );
    assert_eq!(with_tools, quiet);

    let asked = kwargs(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": {"enable_thinking": true},
    }));
    assert_eq!(asked["enable_thinking"], serde_json::json!(true));
    assert!(!asked.contains_key("thinking_mode"), "{asked:?}");
}

/// The reason `force_reasoning` could only ever be `false` before:
/// no template could open a block in the prompt, because no kwargs
/// reached one. Now that they do, the parser has to start inside it
/// -- and the evidence is the rendered prompt, not the model name.
#[test]
fn a_prompt_that_opens_the_reasoning_block_makes_the_first_token_reasoning() {
    let opener = chat_template::PromptTemplate::from_gguf_metadata(
            Some("{{ messages[0].content }}{% if add_generation_prompt and enable_thinking %}<think>{% endif %}"),
            Some("qwen3"),
            false,
            true,
            None,
            None,
        );
    let req = chat_request(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": {"enable_thinking": true},
    }));
    let kwargs = req.resolve_template_kwargs(&opener).unwrap();
    let rendered = prompt_from_messages(&req.messages, &opener, &[], kwargs).expect("renders");
    let prompt = rendered.text();
    assert!(prompt.ends_with("<think>"), "{prompt}");

    // No opening marker will ever arrive, so unparsed this whole
    // deliberation would have been served as the answer.
    let posture = output::OutputPosture::resolve("Qwen3-8B", rendered.generation_prompt());
    let (message, _) = build_response_message(
        "weighing it up</think>Paris.".to_string(),
        &[],
        posture,
        "stop",
    );
    assert_eq!(message.reasoning_content.as_deref(), Some("weighing it up"));
    assert_eq!(message.content.as_deref(), Some("Paris."));

    // Same text, a prompt that did not open the block: the model
    // wrote a stray closer and it stays content.
    let closed = output::OutputPosture::resolve("Qwen3-8B", "<|im_start|>assistant\n");
    let (message, _) = build_response_message(
        "weighing it up</think>Paris.".to_string(),
        &[],
        closed,
        "stop",
    );
    assert_eq!(message.reasoning_content, None);
}

#[test]
fn stop_param_accepts_both_single_string_and_array() {
    let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "stop": "END",
    }))
    .unwrap();
    assert_eq!(req.stop_sequences(), vec!["END".to_string()]);

    let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "stop": ["A", "B"],
    }))
    .unwrap();
    assert_eq!(req.stop_sequences(), vec!["A".to_string(), "B".to_string()]);
}
