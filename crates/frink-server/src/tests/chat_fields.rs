//! The chat request's fields, down to the generation parameters.

use super::*;

/// `max_completion_tokens` is the output budget, as llama-server
/// reads it. It agrees with `max_tokens` or the request is refused
/// naming both, and a zero names the field the caller sent.
#[test]
fn max_completion_tokens_is_the_output_budget() {
    let budget = |extra: serde_json::Value| {
        let mut body =
            serde_json::json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let req = chat_request(body);
        req.validate_supported_fields(crate::off_worker::OffWorker::TEST)
            .map(|()| req.output_budget())
    };
    assert_eq!(
        budget(serde_json::json!({"max_completion_tokens": 7})).unwrap(),
        7
    );
    assert_eq!(budget(serde_json::json!({"max_tokens": 9})).unwrap(), 9);
    assert_eq!(
        budget(serde_json::json!({"max_tokens": 5, "max_completion_tokens": 5})).unwrap(),
        5
    );
    let (status, payload) =
        budget(serde_json::json!({"max_tokens": 5, "max_completion_tokens": 6})).unwrap_err();
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(payload["error"]["param"], "max_completion_tokens");
    let (_, payload) = budget(serde_json::json!({"max_completion_tokens": 0})).unwrap_err();
    assert_eq!(payload["error"]["param"], "max_completion_tokens");
    let (_, payload) = budget(serde_json::json!({"max_tokens": 0})).unwrap_err();
    assert_eq!(payload["error"]["param"], "max_tokens");
}

/// The budget the generation runs under is the alias's.
#[test]
fn max_completion_tokens_reaches_the_generation_params() {
    let req = chat_request(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "max_completion_tokens": 11,
    }));
    let params = req
        .generation_params_for_template(
            crate::off_worker::OffWorker::TEST,
            &graded_template(),
            "Qwen3-8B",
            "",
            crate::sampling_knobs::SamplerModel::absent(),
            crate::api_keys::PriorityCap::NONE,
        )
        .expect("compiles");
    assert_eq!(params.max_tokens, 11);
}

/// The request's `parallel_tool_calls` reaches the posture both
/// routes read: `false` is one call, absent and `true` are all.
#[test]
fn parallel_tool_calls_false_reaches_the_output_posture() {
    let posture = |extra: serde_json::Value| {
        let mut body =
            serde_json::json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        chat_request(body)
            .output_posture(None, crate::policy::parser::ToolCallFormat::Qwen25, "")
            .is_one_call()
    };
    assert!(posture(serde_json::json!({"parallel_tool_calls": false})));
    assert!(!posture(serde_json::json!({"parallel_tool_calls": true})));
    assert!(!posture(serde_json::json!({})));
}

/// The resolver every route calls (`posture_for`) reads the tool
/// grammar off the TEMPLATE: a checkpoint served under a name that
/// says nothing about its family still has its `<function=` calls
/// parsed, and `parallel_tool_calls: false` still keeps one. The
/// Responses and Messages routes took the format from the name and
/// skipped the flag (#681); the name-only constructor is now
/// test-only, so a route cannot go back to it.
#[test]
fn the_posture_reads_the_tool_format_off_the_template_not_the_name() {
    let template = "{% for t in tools %}<function={{ t.function.name }}>\
                        <parameter=x>{% endfor %}{{ messages[0].content }}";
    let active = loaded::ActiveModel {
        load: crate::loaded::LoadId::next(),
        id: None,
        loaded: Loaded::Generative(Arc::new(model_with_template("plain-name", template))),
        batcher: None,
        ceiling: None,
        checkpoint_path: None,
        sampling: Default::default(),
    };
    let tools: Vec<ToolDef> = serde_json::from_value(serde_json::json!([
        {"type": "function", "function": {"name": "a", "parameters":
            {"type": "object", "properties": {"x": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "b", "parameters":
            {"type": "object", "properties": {"x": {"type": "string"}}}}},
    ]))
    .unwrap();
    let text = "<tool_call><function=a><parameter=x>\n1\n</parameter></function></tool_call>\
                    <tool_call><function=b><parameter=x>\n2\n</parameter></function></tool_call>";
    let calls = |extra: serde_json::Value| {
        let mut body =
            serde_json::json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let posture = chat_request(body).posture_for(
            &active,
            &prompt_input::RenderedPrompt::new(String::new(), 0),
        );
        output::parse_output(text, &tools, posture)
            .calls
            .into_iter()
            .map(|c| c.name)
            .collect::<Vec<_>>()
    };
    assert_eq!(calls(serde_json::json!({})), ["a", "b"]);
    assert_eq!(
        calls(serde_json::json!({"parallel_tool_calls": false})),
        ["a"]
    );
}

/// `parallel_tool_calls: false` on the stream: the second call's
/// events are not sent, and the first call and the text are. The
/// parser every route streams through drops them, so the Responses
/// and Messages streams keep the rule too.
#[test]
fn a_stream_with_one_call_sends_only_the_first() {
    let text = "ok <tool_call>{\"name\": \"f\"}</tool_call>\
                    <tool_call>{\"name\": \"g\"}</tool_call>";
    let tools: Vec<ToolDef> = serde_json::from_value(serde_json::json!([
        {"type": "function", "function": {"name": "f"}},
        {"type": "function", "function": {"name": "g"}},
    ]))
    .unwrap();
    for (one, calls) in [(false, 2), (true, 1)] {
        let posture = output::OutputPosture::resolve_full(
            None,
            crate::policy::parser::ToolCallFormat::Qwen25,
            "",
        )
        .one_call(one);
        let opened = std::cell::Cell::new(0);
        let (sent, deltas) = tool_call_deltas(posture.tool_call_parser(&tools).push(text), &opened);
        assert_eq!(
            (sent.as_str(), deltas.len(), opened.get()),
            ("ok ", 2 * calls, calls)
        );
    }
}

/// The wire field reaches the sampler, compiled.
///
/// Serde is the failure mode here, not the grammar engine: an
/// undeclared field is dropped silently and the caller is served
/// unconstrained text with a 200, which is exactly why `logit_bias`
/// is declared on this struct only to be refused by name.
#[test]
fn a_grammar_on_the_chat_wire_reaches_the_generation_params() {
    let req = chat_request(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "grammar": "root ::= \"a\"+",
    }));
    req.validate_supported_fields(crate::off_worker::OffWorker::TEST)
        .expect("a valid grammar is a valid request");
    let params = req
        .generation_params(
            crate::off_worker::OffWorker::TEST,
            crate::sampling_knobs::SamplerModel::absent(),
            crate::api_keys::PriorityCap::NONE,
        )
        .expect("a valid grammar compiles at params time too");
    assert!(
        params.grammar.is_some(),
        "the grammar was dropped between the wire and the sampler"
    );
    assert!(
        params.needs_vocab_logits(),
        "a grammar request that may fold lm_head into a GPU argmax is \
             a grammar request served unconstrained"
    );

    let plain = chat_request(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
    }));
    assert!(plain
        .generation_params(
            crate::off_worker::OffWorker::TEST,
            crate::sampling_knobs::SamplerModel::absent(),
            crate::api_keys::PriorityCap::NONE
        )
        .unwrap()
        .grammar
        .is_none());
}

/// `tool_choice: "required"` used to be a 501. It now compiles the
/// offered tools into a grammar that rides on the params, which is
/// the only thing every decode path shares.
#[test]
fn a_forced_tool_choice_puts_a_grammar_on_the_generation_params() {
    for choice in [
        serde_json::json!("required"),
        serde_json::json!({"type": "function", "function": {"name": "get_weather"}}),
    ] {
        let req = tool_request(choice.clone());
        req.validate_supported_fields(crate::off_worker::OffWorker::TEST)
            .unwrap_or_else(|e| panic!("{choice} is a valid request: {e:?}"));
        let params = req
            .generation_params_for_template(
                crate::off_worker::OffWorker::TEST,
                &graded_template(),
                "Qwen3-8B",
                "",
                crate::sampling_knobs::SamplerModel::absent(),
                crate::api_keys::PriorityCap::NONE,
            )
            .unwrap_or_else(|e| panic!("{choice} compiles: {e:?}"));
        let grammar = params
            .grammar
            .as_ref()
            .unwrap_or_else(|| panic!("{choice} was accepted and then not enforced"));
        assert!(
            grammar.is_awaiting_trigger(),
            "the model must be free to think before it calls"
        );
        assert!(
            !grammar.allows_eog(),
            "{choice} must not be able to end the turn without a call"
        );
        // The bug that has been fixed three times: a constrained
        // request that lets a backend fold lm_head+argmax on device
        // is a constrained request served unconstrained. A LAZY
        // grammar needs the vocabulary from the FIRST token, because
        // its trigger can fire on any of them.
        assert!(
            params.needs_vocab_logits(),
            "{choice} would let a backend return a token id instead of logits"
        );
        assert!(
            !generate::greedy_gpu_fold_allowed(&params),
            "{choice} at temperature 0 must still refuse the greedy GPU fold"
        );
    }
}

/// `auto` and `none` force nothing, and must not acquire a grammar.
#[test]
fn an_unforced_tool_choice_leaves_the_generation_unconstrained() {
    for choice in [serde_json::json!("auto"), serde_json::json!("none")] {
        let req = tool_request(choice.clone());
        req.validate_supported_fields(crate::off_worker::OffWorker::TEST)
            .expect("still supported");
        let params = match req.generation_params_for_template(
            crate::off_worker::OffWorker::TEST,
            &graded_template(),
            "Qwen3-8B",
            "",
            crate::sampling_knobs::SamplerModel::absent(),
            crate::api_keys::PriorityCap::NONE,
        ) {
            Ok(p) => p,
            Err((status, _)) => panic!("{choice} has no constraint to compile: {status}"),
        };
        assert!(
            params.grammar.is_none(),
            "{choice} does not force a call and must not be constrained"
        );
    }
}

/// Every refusal a forced choice can produce names the field, and
/// none of them is a silent downgrade to `auto`.
#[test]
fn a_forced_tool_choice_refuses_rather_than_quietly_not_forcing() {
    // No tools to choose between.
    let req = chat_request(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "tool_choice": "required",
    }));
    let (status, _) = req
        .validate_supported_fields(crate::off_worker::OffWorker::TEST)
        .expect_err("nothing to call");
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // A name that is not on offer.
    let req = tool_request(serde_json::json!({"type": "function", "function": {"name": "nope"}}));
    let (status, Json(body)) = req
        .validate_supported_fields(crate::off_worker::OffWorker::TEST)
        .expect_err("no such tool");
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["param"], "tool_choice");

    // An object that names nothing at all.
    let req = tool_request(serde_json::json!({"type": "function"}));
    let (status, _) = req
        .validate_supported_fields(crate::off_worker::OffWorker::TEST)
        .expect_err("names nothing");
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Two constraints on one generation.
    let req = chat_request(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [weather_tool()],
        "tool_choice": "required",
        "grammar": "root ::= \"a\"+",
    }));
    let (status, _) = req
        .validate_supported_fields(crate::off_worker::OffWorker::TEST)
        .expect_err("a grammar and a forced call are two constraints");
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // A checkpoint whose wire format has no grammar is refused by
    // name at params time, when the served model is known. GLM and
    // gemma4 both used to stand here and are forced now;
    // muse_glimmer is the one `tool_grammar::wire::shape` still
    // refuses, and the refusal says which format and why.
    let req = tool_request(serde_json::json!("required"));
    let (status, Json(body)) = match req.generation_params_for_template(
        crate::off_worker::OffWorker::TEST,
        &graded_template(),
        "muse-glimmer-8b",
        "",
        crate::sampling_knobs::SamplerModel::absent(),
        crate::api_keys::PriorityCap::NONE,
    ) {
        Err(e) => e,
        Ok(_) => panic!("a muse_glimmer call's boundary is a channel, not a marker"),
    };
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("muse_glimmer"),
        "{body}"
    );

    // And the format this once refused is served: a served model
    // whose name resolves to gemma4 reaches a grammar rather than a
    // 501. `generation_params_for_template` is the only place a
    // forced choice becomes one, so this is the request-level
    // evidence that the wire work is wired.
    let req = tool_request(serde_json::json!("required"));
    let params = req
        .generation_params_for_template(
            crate::off_worker::OffWorker::TEST,
            &graded_template(),
            "gemma-4-E2B-it",
            "",
            crate::sampling_knobs::SamplerModel::absent(),
            crate::api_keys::PriorityCap::NONE,
        )
        .expect("a gemma4 forced tool_choice is served");
    assert!(
        params.grammar.is_some(),
        "a forced tool_choice must arrive as the generation's grammar"
    );
}

/// A grammar that does not parse is refused before any work, and
/// the refusal names the field and the parser's own diagnostic.
#[test]
fn an_unparseable_grammar_on_the_chat_wire_is_a_400() {
    let req = chat_request(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "grammar": "root ::= \"a",
    }));
    let (status, Json(body)) = req
        .validate_supported_fields(crate::off_worker::OffWorker::TEST)
        .expect_err("this does not parse");
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["param"], "grammar");
    assert!(
        req.generation_params(
            crate::off_worker::OffWorker::TEST,
            crate::sampling_knobs::SamplerModel::absent(),
            crate::api_keys::PriorityCap::NONE
        )
        .is_err(),
        "and again at params time"
    );
}

/// `response_format: json_schema` used to be a 501 naming the
/// missing converter. It is served now, and the request-level
/// evidence is that the schema reaches `generation_params` as a
/// grammar -- there is exactly one place a `response_format` is
/// decided, so a route that validated it and then forgot to apply
/// it is the failure this asserts against.
#[test]
fn response_format_json_schema_becomes_the_requests_grammar() {
    let req = chat_request(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "x", "schema": {"type": "boolean"}},
        },
    }));
    req.validate_supported_fields(crate::off_worker::OffWorker::TEST)
        .expect("a boolean schema converts");
    let params = req
        .generation_params(
            crate::off_worker::OffWorker::TEST,
            crate::sampling_knobs::SamplerModel::absent(),
            crate::api_keys::PriorityCap::NONE,
        )
        .expect("and compiles");
    let grammar = params.grammar.expect("the schema is the grammar");
    let mut g = (*grammar).clone();
    g.accept_token(0, b"true").expect("a boolean is accepted");
    assert!(g.allows_eog(), "and completes the parse");
}

/// A schema the converter will not compile is a 400 naming the
/// keyword, at both the validation and the params seam -- never a
/// 500, and never a grammar that is approximately the schema.
#[test]
fn an_unconvertible_response_format_schema_is_a_400_naming_the_keyword() {
    let req = chat_request(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "x", "schema": {"type": "integer", "minimum": 3}},
        },
    }));
    let (status, Json(body)) = req
        .validate_supported_fields(crate::off_worker::OffWorker::TEST)
        .expect_err("minimum has no grammar in this port");
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        body["error"]["message"]
            .as_str()
            .expect("a message")
            .contains("minimum"),
        "the refusal must name the keyword: {body}"
    );
    assert!(
        req.generation_params(
            crate::off_worker::OffWorker::TEST,
            crate::sampling_knobs::SamplerModel::absent(),
            crate::api_keys::PriorityCap::NONE
        )
        .is_err(),
        "and again at params time"
    );
}

/// A forced `tool_choice` and a `response_format` schema are two
/// constraints on one generation. The refusal used to be spelled
/// against `self.grammar` alone, so the schema spelling walked past
/// it and `generation_params_for_template` overwrote the schema's
/// grammar with the tool-call one.
#[test]
fn a_forced_tool_choice_and_a_schema_are_two_constraints() {
    let req = chat_request(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "tool_choice": "required",
        "tools": [{
            "type": "function",
            "function": {"name": "f", "parameters": {"type": "object"}},
        }],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "x", "schema": {"type": "boolean"}},
        },
    }));
    let (status, Json(body)) = req
        .validate_supported_fields(crate::off_worker::OffWorker::TEST)
        .expect_err("two constraints, one generation");
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["param"], "tool_choice");
}

/// A chat client that omits `max_tokens` wants an answer, not
/// OpenAI's legacy 16-token completion fragment.
#[test]
fn an_omitted_output_budget_is_a_whole_answer_not_sixteen_tokens() {
    let req = chat_request(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
    }));
    assert_eq!(req.output_budget(), DEFAULT_CHAT_MAX_TOKENS);
}

/// A knob the wire accepts must reach the sampler. Serde declaring
/// `min_p` is only half of it: the field spent two commits resolved
/// to a hardcoded `0.0` on both routes, which is exactly the
/// silently-dropped-parameter bug, just one layer further in.
#[test]
fn min_p_reaches_the_sampler_from_the_chat_wire() {
    let asked = chat_request(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "min_p": 0.07,
    }));
    assert_eq!(
        asked
            .sampling_params(crate::sampling_knobs::SamplerModel::absent())
            .expect("knobs")
            .min_p,
        0.07
    );

    let silent = chat_request(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
    }));
    assert_eq!(
        silent
            .sampling_params(crate::sampling_knobs::SamplerModel::absent())
            .expect("knobs")
            .min_p,
        0.0,
        "an unset min_p must be off, not llama.cpp's CLI default"
    );
}

/// The whole-response cache is keyed on the sampler settings, and a
/// setting left OUT of that key means two requests differing only in
/// it share one answer: the second caller silently gets output
/// computed under the first caller's parameters.
///
/// Every knob the wire accepts is checked, not just the new one --
/// this is the assertion that would have caught `min_p` being added
/// to the sampler and forgotten here.
#[test]
fn no_sampler_knob_is_missing_from_the_cache_key() {
    let base = serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "seed": 1,
    });
    let load = crate::loaded::LoadId::next();
    let key_for = |body: serde_json::Value| {
        let req = chat_request(body);
        let params = req
            .generation_params(
                crate::off_worker::OffWorker::TEST,
                crate::sampling_knobs::SamplerModel::absent(),
                crate::api_keys::PriorityCap::NONE,
            )
            .expect("params");
        req.cache_key(load, "prompt", &params, req.seed)
    };
    let baseline = key_for(base.clone());
    for (knob, value) in [
        ("temperature", serde_json::json!(0.5)),
        ("top_p", serde_json::json!(0.9)),
        ("min_p", serde_json::json!(0.05)),
        ("top_k", serde_json::json!(40)),
        ("repetition_penalty", serde_json::json!(1.1)),
        ("presence_penalty", serde_json::json!(0.3)),
        ("frequency_penalty", serde_json::json!(0.3)),
        (
            "samplers",
            serde_json::json!(["penalties", "top_p", "top_k", "min_p", "temperature"]),
        ),
    ] {
        let mut body = base.clone();
        body[knob] = value;
        assert_ne!(
            key_for(body),
            baseline,
            "`{knob}` is not in the cache key: two requests differing \
                 only in it would share one cached answer"
        );
    }
}

/// The sampler half's twin, for the constraints. Each of these
/// changes the answer and changes NOTHING about the rendered
/// prompt, so an omission is invisible until a caller compares two
/// answers it never sees side by side (#35).
///
/// `grammar` here is the wire field; `response_format:
/// {"type":"json_schema"}` and a forced `tool_choice` compile to a
/// grammar through the same `GenerationParams::grammar`, so they are
/// keyed by the same field being keyed at all.
#[test]
fn no_constraint_is_missing_from_the_cache_key() {
    let base = serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "pick one"}],
    });
    let load = crate::loaded::LoadId::next();
    let key_for = |body: serde_json::Value| {
        let req = chat_request(body);
        let params = req
            .generation_params(
                crate::off_worker::OffWorker::TEST,
                crate::sampling_knobs::SamplerModel::absent(),
                crate::api_keys::PriorityCap::NONE,
            )
            .expect("params");
        req.cache_key(load, "prompt", &params, req.seed)
    };
    let baseline = key_for(base.clone());
    for (field, value) in [
        ("grammar", serde_json::json!("root ::= \"yes\" | \"no\"")),
        (
            "response_format",
            serde_json::json!({"type": "json_object"}),
        ),
        (
            "response_format",
            serde_json::json!({"type": "json_schema", "json_schema": {
                "name": "answer",
                "schema": {"type": "object", "properties": {"a": {"type": "string"}}}
            }}),
        ),
        ("ignore_eos", serde_json::json!(true)),
        ("stop", serde_json::json!(["\n"])),
        ("max_tokens", serde_json::json!(7)),
    ] {
        let mut body = base.clone();
        body[field] = value.clone();
        assert_ne!(
            key_for(body),
            baseline,
            "`{field}: {value}` is not in the cache key: two requests \
                 differing only in it would share one cached answer"
        );
    }
}

/// Serde already tells absent from zero -- an absent field became
/// the default -- so a 0 here is one the caller wrote, and a
/// zero-token budget is a request that can never become decodable.
#[test]
fn an_explicit_zero_output_budget_is_a_client_error() {
    let req = chat_request(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 0,
    }));
    let (status, body) = req
        .validate_supported_fields(crate::off_worker::OffWorker::TEST)
        .expect_err("rejected");
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["param"], serde_json::json!("max_tokens"));
}
