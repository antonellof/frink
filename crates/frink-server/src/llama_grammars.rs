//! The grammar of a turn that may call tools, held to llama-server's:
//! `tool_choice: "auto"`, and the forced ones of the requests that name
//! one.
//!
//! `tools/oracle/chat_parse.cpp --grammars` records, for each request in
//! `tests/llama_grammars/requests.json`, the grammar the pin samples a
//! template's calls with: whether it is lazy, its triggers and its GBNF.
//! Here the same request takes this server's path
//! ([`ChatCompletionRequest::generation_params_for_template`]), and the
//! two grammars are searched together: in every state a text leads to, both
//! must allow the same next characters and agree on whether the turn may
//! end ([`first_disagreement`]). Their rule names and layout may differ.
//!
//! [`checked_in_grammars_match_libllama`] runs on every PR, over goldens
//! CI's oracle job regenerates. [`census`], ignored, asks every template
//! llama.cpp bundles whether this server constrains it, and holds the
//! templates it leaves free to [`FREE`].

use frink_models::grammar::Grammar;
use serde_json::{json, Map, Value};

use crate::chat_template::PromptTemplate;
use crate::ChatCompletionRequest;

const REQUESTS: &str = include_str!("../tests/llama_grammars/requests.json");

/// What one request's calls are sampled under.
#[derive(Debug)]
enum Outcome {
    Grammar(Box<Grammar>),
    Free,
    Refused,
    /// No prompt for it, with the error: a continuation this server does not
    /// write, or a template it does not render.
    Unserved(axum::http::StatusCode, String),
}

fn frink(source: &str, spec: &Value, request: &Value) -> Outcome {
    let template = PromptTemplate::as_served(source, "<s>", "</s>", Map::new());
    let mut body = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "Hi"}],
        "tools": request.get("tools").unwrap_or(&spec["tools"]),
    });
    for key in [
        "parallel_tool_calls",
        "tool_choice",
        "continue_final_message",
    ] {
        if let Some(value) = request.get(key) {
            body[key] = value.clone();
        }
    }
    if let Some(message) = request.get("assistant") {
        let mut message = message.clone();
        message["role"] = json!("assistant");
        body["messages"].as_array_mut().unwrap().push(message);
    }
    let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
    let kwargs = request.resolve_template_kwargs(&template);
    let prompt = match request.render_prompt(
        &request.messages,
        &template,
        &request.tools,
        kwargs,
        "oracle",
    ) {
        Ok(prompt) => prompt,
        Err((status, body)) => {
            let message = body.0["error"]["message"].as_str().unwrap_or_default();
            return Outcome::Unserved(status, message.to_string());
        }
    };
    sampled_under(&request, &template, prompt.generation_prompt())
}

/// What `request` is sampled under after a prompt that ends in
/// `generation_prompt`.
fn sampled_under(
    request: &ChatCompletionRequest,
    template: &PromptTemplate,
    generation_prompt: &str,
) -> Outcome {
    // A served name of no family: the template decides.
    match request.generation_params_for_template(
        crate::off_worker::OffWorker::TEST,
        template,
        "oracle",
        generation_prompt,
        crate::sampling_knobs::SamplerModel::absent(),
        crate::api_keys::PriorityCap::NONE,
    ) {
        Ok(params) => match params.grammar {
            Some(g) => Outcome::Grammar(Box::new((*g).clone())),
            None => Outcome::Free,
        },
        Err((status, _)) => {
            assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
            Outcome::Refused
        }
    }
}

/// The characters tried in every state: printable ASCII, the whitespace
/// the rules name, two that only a string may hold or must refuse, and
/// the one DeepSeek's tags are spelled with.
fn alphabet() -> impl Iterator<Item = char> {
    (' '..='~').chain(['\n', '\t', '\u{e9}', '\u{7f}', '｜'])
}

/// How many pairs of states one comparison visits at most. Only nested
/// values have more: every other grammar here is searched to the end.
const STATES: usize = 1500;

fn takes(g: &Grammar, c: char) -> Option<Grammar> {
    let mut next = g.clone();
    next.accept_str(c.encode_utf8(&mut [0; 4])).ok()?;
    (!next.is_dead()).then_some(next)
}

/// Visits the states `ours` and `theirs` reach on the same texts, the
/// least nested first, and returns the first text after which they allow
/// different characters or disagree about the end.
fn first_disagreement(ours: &Grammar, theirs: &Grammar) -> Option<String> {
    let key = |a: &Grammar, b: &Grammar| format!("{:?}|{:?}", a.stacks(), b.stacks());
    let depth = |g: &Grammar| g.stacks().iter().map(|s| s.len()).max().unwrap_or(0);
    let mut seen = std::collections::HashSet::from([key(ours, theirs)]);
    let mut queue =
        std::collections::BTreeMap::from([((0, 0), (ours.clone(), theirs.clone(), String::new()))]);
    let mut ends = 0;
    while let Some((_, (a, b, text))) = queue.pop_first() {
        if a.allows_eog() != b.allows_eog() {
            return Some(format!(
                "{text:?}: end {} / {}",
                a.allows_eog(),
                b.allows_eog()
            ));
        }
        ends += usize::from(a.allows_eog());
        for c in alphabet() {
            match (takes(&a, c), takes(&b, c)) {
                (Some(x), Some(y)) => {
                    if seen.len() < STATES && seen.insert(key(&x, &y)) {
                        queue.insert((depth(&x), seen.len()), (x, y, format!("{text}{c}")));
                    }
                }
                (None, None) => {}
                (x, _) => {
                    let who = if x.is_some() { "ours" } else { "theirs" };
                    return Some(format!("{text:?}: only {who} takes {c:?}"));
                }
            }
        }
    }
    (ends == 0).then(|| format!("no text ends within {STATES} states"))
}

/// Both grammars from where they start: the first character of the reply,
/// or the call that the trigger opens.
fn compare(ours: &Grammar, golden: &Value) -> Result<(), String> {
    let triggers = golden["triggers"].as_array().unwrap();

    // Solar's call has the id of llama.cpp's own probe in it
    // (`crate::policy::parser::solar`); here an id is any text.
    let grammar = golden["grammar"].as_str().unwrap().replace(
        r#""call00001<|tool_call:name|>""#,
        r#"[^<]+ "<|tool_call:name|>""#,
    );
    let mut theirs = Grammar::from_str_with_root(&grammar, "root")
        .map_err(|e| format!("llama.cpp's grammar does not parse here: {e}"))?;
    if golden["lazy"] == json!(true) {
        for trigger in triggers {
            for text in fires_on(trigger)? {
                let (mut ours, mut theirs) = (ours.clone(), theirs.clone());
                fire(&mut ours, text)?;
                theirs.accept_str(text).map_err(|e| e.to_string())?;
                if let Some(at) = first_disagreement(&ours, &theirs) {
                    return Err(at);
                }
            }
        }
        return Ok(());
    } else if ours.is_lazy() || !triggers.is_empty() {
        return Err("only one of the two waits for a trigger".to_string());
    } else {
        // The generation prompt, which is in a forced call's grammar.
        theirs
            .accept_str(golden["prompt"].as_str().unwrap())
            .map_err(|e| format!("llama.cpp's grammar does not take its prompt: {e}"))?;
    }
    match first_disagreement(ours, &theirs) {
        None => Ok(()),
        Some(at) => Err(at),
    }
}

/// Texts that llama.cpp's `trigger` fires on with their last character: a
/// word is itself, and its one pattern is written out here.
fn fires_on(trigger: &Value) -> Result<Vec<&str>, String> {
    let value = trigger["value"].as_str().unwrap();
    match (trigger["type"].as_str(), value) {
        (Some("word"), word) => Ok(vec![word]),
        (Some("pattern"), r#"\{\s*"name"\s*:"#) => Ok(vec![r#"{"name":"#, "{\n  \"name\" :"]),
        _ => Err(format!("llama.cpp triggers on the pattern {value:?}")),
    }
}

/// Whether llama.cpp's grammar takes the generation prompt it is fed.
fn takes_its_prompt(golden: &Value) -> bool {
    let grammar = golden["grammar"].as_str().unwrap();
    let mut grammar = Grammar::from_str_with_root(grammar, "root").unwrap();
    golden["prompt"]
        .as_str()
        .is_none_or(|prompt| grammar.accept_str(prompt).is_ok())
}

/// Feeds the trigger to ours, as a turn that opens a call feeds it.
fn fire(ours: &mut Grammar, word: &str) -> Result<(), String> {
    if !ours.is_awaiting_trigger() || !ours.allows_eog() {
        return Err("the turn cannot end without a call".to_string());
    }
    let (last, head) = word
        .char_indices()
        .next_back()
        .map(|(i, _)| (&word[i..], &word[..i]))
        .unwrap();
    ours.accept_token(0, head.as_bytes())
        .map_err(|e| e.to_string())?;
    if !ours.is_awaiting_trigger() {
        return Err(format!("fires before {word:?} is complete"));
    }
    ours.accept_token(0, last.as_bytes())
        .map_err(|e| e.to_string())?;
    if ours.is_awaiting_trigger() {
        return Err(format!("does not fire on {word:?}"));
    }
    Ok(())
}

/// One request's outcome beside llama-server's, or how they differ.
fn judge(source: &str, spec: &Value, request: &Value, theirs: &Value) -> Result<(), String> {
    match (frink(source, spec, request), theirs["error"].as_str()) {
        (Outcome::Refused, Some(_)) => Ok(()),
        (Outcome::Unserved(status, _), _) => Err(status.as_str().to_string()),
        // It throws where its own grammar does not take its own prompt.
        (Outcome::Refused, None) if !takes_its_prompt(theirs) => Ok(()),
        (Outcome::Refused, None) => Err("a 400 llama-server does not answer".to_string()),
        (_, Some(e)) => Err(format!("llama-server refuses: {e}")),
        (Outcome::Free, None) => Err("free".to_string()),
        (Outcome::Grammar(g), None) => compare(&g, theirs),
    }
}

/// Every request over the checked-in templates: the same grammar, a 400
/// exactly where llama-server's is, and a call left free only for the
/// schemas listed.
#[test]
fn checked_in_grammars_match_libllama() {
    let spec: Value = serde_json::from_str(REQUESTS).unwrap();
    let checked_in = [
        (
            include_str!("../tests/llama_grammars/Qwen-Qwen3-0.6B.jinja"),
            include_str!("../tests/llama_grammars/Qwen-Qwen3-0.6B.json"),
            "hermes",
        ),
        (
            include_str!("../tests/llama_renders/mistralai-NemoChonk.jinja"),
            include_str!("../tests/llama_grammars/mistralai-NemoChonk.json"),
            "ministral3",
        ),
        (
            include_str!("../tests/llama_grammars/Qwen3-Coder.jinja"),
            include_str!("../tests/llama_grammars/Qwen3-Coder.json"),
            "qwen3-coder",
        ),
        (
            include_str!("../tests/llama_grammars/Qwen3.5-4B.jinja"),
            include_str!("../tests/llama_grammars/Qwen3.5-4B.json"),
            "qwen3.5",
        ),
        (
            include_str!("../tests/llama_grammars/openai-gpt-oss-120b.jinja"),
            include_str!("../tests/llama_grammars/openai-gpt-oss-120b.json"),
            "gpt-oss",
        ),
        (
            include_str!("../tests/llama_grammars/google-gemma-4-31B-it.jinja"),
            include_str!("../tests/llama_grammars/google-gemma-4-31B-it.json"),
            "gemma-4",
        ),
        (
            include_str!("../tests/llama_grammars/meta-llama-Llama-3.1-8B-Instruct.jinja"),
            include_str!("../tests/llama_grammars/meta-llama-Llama-3.1-8B-Instruct.json"),
            "llama-3.1",
        ),
        (
            include_str!("../tests/llama_renders/GLM-4.6.jinja"),
            include_str!("../tests/llama_grammars/GLM-4.6.json"),
            "glm-4.6",
        ),
        (
            include_str!("../tests/llama_renders/GLM-4.7-Flash.jinja"),
            include_str!("../tests/llama_grammars/GLM-4.7-Flash.json"),
            "glm-4.7",
        ),
        (
            include_str!("../tests/llama_grammars/poolside-Laguna-XS.2.jinja"),
            include_str!("../tests/llama_grammars/poolside-Laguna-XS.2.json"),
            "laguna",
        ),
        (
            include_str!("../tests/llama_renders/MiniMax-M2.jinja"),
            include_str!("../tests/llama_grammars/MiniMax-M2.json"),
            "minimax-m2",
        ),
        (
            include_str!("../tests/llama_renders/deepseek-ai-DeepSeek-V4.jinja"),
            include_str!("../tests/llama_grammars/deepseek-ai-DeepSeek-V4.json"),
            "deepseek-v4",
        ),
        (
            include_str!("../tests/llama_grammars/mistralai-Mistral-Nemo-Instruct-2407.jinja"),
            include_str!("../tests/llama_grammars/mistralai-Mistral-Nemo-Instruct-2407.json"),
            "nemo",
        ),
        (
            include_str!("../tests/llama_renders/MiniMax-M3.jinja"),
            include_str!("../tests/llama_grammars/MiniMax-M3.json"),
            "minimax-m3",
        ),
        (
            include_str!("../tests/llama_grammars/inclusionai-ling-3.0-flash.jinja"),
            include_str!("../tests/llama_grammars/inclusionai-ling-3.0-flash.json"),
            "ling-3",
        ),
        (
            include_str!("../tests/llama_grammars/Kimi-K2-Thinking.jinja"),
            include_str!("../tests/llama_grammars/Kimi-K2-Thinking.json"),
            "kimi-k2",
        ),
        (
            include_str!("../tests/llama_grammars/Mistral-Small-3.2-24B-Instruct-2506.jinja"),
            include_str!("../tests/llama_grammars/Mistral-Small-3.2-24B-Instruct-2506.json"),
            "mistral-small-3.2",
        ),
        (
            include_str!("../tests/llama_grammars/LFM2.5-8B-A1B.jinja"),
            include_str!("../tests/llama_grammars/LFM2.5-8B-A1B.json"),
            "lfm2.5",
        ),
        (
            include_str!("../tests/llama_grammars/LFM2-8B-A1B.jinja"),
            include_str!("../tests/llama_grammars/LFM2-8B-A1B.json"),
            "lfm2",
        ),
        (
            include_str!("../tests/llama_grammars/unsloth-Apriel-1.5.jinja"),
            include_str!("../tests/llama_grammars/unsloth-Apriel-1.5.json"),
            "apriel-1.5",
        ),
        (
            include_str!("../tests/llama_grammars/Apriel-1.6-15b-Thinker-fixed.jinja"),
            include_str!("../tests/llama_grammars/Apriel-1.6-15b-Thinker-fixed.json"),
            "apriel-1.6",
        ),
        (
            include_str!("../tests/llama_grammars/NVIDIA-Nemotron-Nano-v2.jinja"),
            include_str!("../tests/llama_grammars/NVIDIA-Nemotron-Nano-v2.json"),
            "nemotron-nano-v2",
        ),
        (
            include_str!("../tests/llama_grammars/MiniMax-M1.jinja"),
            include_str!("../tests/llama_grammars/MiniMax-M1.json"),
            "minimax-m1",
        ),
        (
            include_str!("../tests/llama_grammars/GigaChat3-10B-A1.8B.jinja"),
            include_str!("../tests/llama_grammars/GigaChat3-10B-A1.8B.json"),
            "gigachat3",
        ),
        (
            include_str!("../tests/llama_grammars/GigaChat3.1-10B-A1.8B.jinja"),
            include_str!("../tests/llama_grammars/GigaChat3.1-10B-A1.8B.json"),
            "gigachat3_1",
        ),
        (
            include_str!("../tests/llama_grammars/Apertus-8B-Instruct.jinja"),
            include_str!("../tests/llama_grammars/Apertus-8B-Instruct.json"),
            "apertus",
        ),
        (
            include_str!("../tests/llama_grammars/swiss-ai-Apertus-v1.5.jinja"),
            include_str!("../tests/llama_grammars/swiss-ai-Apertus-v1.5.json"),
            "apertus1_5",
        ),
        (
            include_str!("../tests/llama_grammars/OVHaiLLM-Olala-v1.0-mini.jinja"),
            include_str!("../tests/llama_grammars/OVHaiLLM-Olala-v1.0-mini.json"),
            "olala",
        ),
        (
            include_str!("../tests/llama_grammars/openbmb-MiniCPM5-1B.jinja"),
            include_str!("../tests/llama_grammars/openbmb-MiniCPM5-1B.json"),
            "minicpm5",
        ),
        (
            include_str!("../tests/llama_grammars/upstage-Solar-Open-100B.jinja"),
            include_str!("../tests/llama_grammars/upstage-Solar-Open-100B.json"),
            "solar",
        ),
        (
            include_str!("../tests/llama_grammars/meetkai-functionary-medium-v3.1.jinja"),
            include_str!("../tests/llama_grammars/meetkai-functionary-medium-v3.1.json"),
            "functionary-v3.1",
        ),
    ];
    let wrong: Vec<String> = std::thread::scope(|scope| {
        let walks: Vec<_> = checked_in
            .iter()
            .flat_map(|(source, golden, name)| {
                let golden: Value = serde_json::from_str(golden).unwrap();
                spec["requests"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|request| {
                        let case = request["name"].as_str().unwrap();
                        let (theirs, spec) = (golden[case].clone(), &spec);
                        scope.spawn(move || {
                            judge(source, spec, request, &theirs)
                                .err()
                                .map(|line| format!("{name}/{case}: {line}"))
                        })
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        walks
            .into_iter()
            .filter_map(|w| w.join().unwrap())
            .collect()
    });
    assert_eq!(wrong, DIFFER, "{wrong:#?}");
}

/// Tools whose calls stay free: `crate::grammar_request`'s converter
/// refuses the keyword, where llama.cpp's has a rule for it (the range,
/// `allOf`) or leaves it out of the grammar; and Ministral 3 and gpt-oss
/// arguments that are no object, which their reply parse cannot hand
/// back. And the
/// forced calls of the lazy families, which wait for the call's
/// marker here and run from the first token there
/// (`crate::tool_grammar`). In an open thought llama.cpp's forced rule
/// also takes a `<tool_call>` that starts no call, as the end of one
/// text and the start of the next; its own parser then fails the reply.
/// And its gpt-oss rule takes any offered tool where the choice names
/// one; here only that one. `501` is a continued message whose prompt this
/// server does not write (`crate::continuation`): a thought for a template
/// without one, and every gpt-oss reply
/// ([`a_gpt_oss_call_is_held_to_where_a_continued_reply_stands`]).
const DIFFER: &[&str] = &[
    "hermes/schema: integer range: free",
    "hermes/schema: unanchored pattern: free",
    "hermes/schema: broken pattern: free",
    "hermes/schema: email format: free",
    "hermes/schema: allOf: free",
    "hermes/schema: not: free",
    "hermes/required: only one of the two waits for a trigger",
    "hermes/required, one call: only one of the two waits for a trigger",
    "hermes/named: only one of the two waits for a trigger",
    "hermes/continue: thought, required: only one of the two waits for a trigger",
    "hermes/continue: answer, required: only one of the two waits for a trigger",
    "hermes/continue: thought and answer, required: only one of the two waits for a trigger",
    "hermes/continue: closed thought, required: only one of the two waits for a trigger",
    "ministral3/schema: integer range: free",
    "ministral3/schema: unanchored pattern: free",
    "ministral3/schema: broken pattern: free",
    "ministral3/schema: email format: free",
    "ministral3/schema: allOf: free",
    "ministral3/schema: not: free",
    "ministral3/schema: not an object: free",
    "ministral3/required: only one of the two waits for a trigger",
    "ministral3/required, one call: only one of the two waits for a trigger",
    "ministral3/named: only one of the two waits for a trigger",
    "ministral3/continue: thought, required: only one of the two waits for a trigger",
    "ministral3/continue: answer, required: only one of the two waits for a trigger",
    "ministral3/continue: thought and answer, required: only one of the two waits for a trigger",
    "ministral3/continue: closed thought, required: only one of the two waits for a trigger",
    "qwen3-coder/schema: integer range: free",
    "qwen3-coder/continue: thought: 501",
    "qwen3-coder/continue: thought, required: 501",
    "qwen3-coder/continue: thought and answer: 501",
    "qwen3-coder/continue: thought and answer, required: 501",
    "qwen3-coder/continue: closed thought, required: 501",
    "qwen3.5/schema: integer range: free",
    "qwen3.5/required: \"<tool_call>\": only theirs takes ' '",
    "qwen3.5/required, one call: \"<tool_call>\": only theirs takes ' '",
    "qwen3.5/named: \"<tool_call>\": only theirs takes ' '",
    "qwen3.5/continue: thought, required: \"<tool_call>\": only theirs takes ' '",
    "gpt-oss/schema: integer range: free",
    "gpt-oss/schema: unanchored pattern: free",
    "gpt-oss/schema: broken pattern: free",
    "gpt-oss/schema: email format: free",
    "gpt-oss/schema: allOf: free",
    "gpt-oss/schema: not: free",
    "gpt-oss/schema: not an object: free",
    "gpt-oss/named: \" to=functions.\": only theirs takes 'g'",
    "gpt-oss/continue: thought: 501",
    "gpt-oss/continue: thought, required: 501",
    "gpt-oss/continue: answer: 501",
    "gpt-oss/continue: answer, required: 501",
    "gpt-oss/continue: thought and answer: 501",
    "gpt-oss/continue: thought and answer, required: 501",
    "gpt-oss/continue: closed thought, required: 501",
    "gpt-oss/continue: inside a call: 501",
    "gemma-4/named: \"<|tool_call>call:\": only theirs takes 'g'",
    "llama-3.1/schema: integer range: free",
    "llama-3.1/schema: unanchored pattern: free",
    "llama-3.1/schema: broken pattern: free",
    "llama-3.1/schema: email format: free",
    "llama-3.1/schema: allOf: free",
    "llama-3.1/schema: not: free",
    "llama-3.1/required: only one of the two waits for a trigger",
    "llama-3.1/required, one call: only one of the two waits for a trigger",
    "llama-3.1/named: only one of the two waits for a trigger",
    "llama-3.1/continue: thought: 501",
    "llama-3.1/continue: thought, required: 501",
    "llama-3.1/continue: answer, required: only one of the two waits for a trigger",
    "llama-3.1/continue: thought and answer: 501",
    "llama-3.1/continue: thought and answer, required: 501",
    "llama-3.1/continue: closed thought, required: 501",
    "glm-4.6/schema: integer range: free",
    "glm-4.6/schema: not: free",
    "glm-4.6/required: only one of the two waits for a trigger",
    "glm-4.6/required, one call: only one of the two waits for a trigger",
    "glm-4.6/named: only one of the two waits for a trigger",
    "glm-4.6/continue: thought, required: only one of the two waits for a trigger",
    "glm-4.6/continue: answer, required: only one of the two waits for a trigger",
    "glm-4.6/continue: thought and answer, required: only one of the two waits for a trigger",
    "glm-4.6/continue: closed thought, required: only one of the two waits for a trigger",
    "glm-4.7/schema: integer range: free",
    "glm-4.7/schema: not: free",
    "glm-4.7/required: only one of the two waits for a trigger",
    "glm-4.7/required, one call: only one of the two waits for a trigger",
    "glm-4.7/named: only one of the two waits for a trigger",
    "glm-4.7/continue: thought, required: only one of the two waits for a trigger",
    "glm-4.7/continue: answer, required: only one of the two waits for a trigger",
    "glm-4.7/continue: thought and answer, required: only one of the two waits for a trigger",
    "glm-4.7/continue: closed thought, required: only one of the two waits for a trigger",
    "laguna/schema: integer range: free",
    "laguna/schema: not: free",
    "laguna/required: only one of the two waits for a trigger",
    "laguna/required, one call: only one of the two waits for a trigger",
    "laguna/named: only one of the two waits for a trigger",
    "laguna/continue: thought, required: only one of the two waits for a trigger",
    "laguna/continue: answer, required: only one of the two waits for a trigger",
    "laguna/continue: thought and answer, required: only one of the two waits for a trigger",
    "laguna/continue: closed thought, required: only one of the two waits for a trigger",
    "minimax-m2/schema: integer range: free",
    "minimax-m2/schema: not: free",
    "minimax-m2/required: only one of the two waits for a trigger",
    "minimax-m2/required, one call: only one of the two waits for a trigger",
    "minimax-m2/named: only one of the two waits for a trigger",
    "minimax-m2/continue: thought, required: only one of the two waits for a trigger",
    "minimax-m2/continue: answer, required: only one of the two waits for a trigger",
    "minimax-m2/continue: thought and answer, required: only one of the two waits for a trigger",
    "minimax-m2/continue: closed thought, required: only one of the two waits for a trigger",
    "deepseek-v4/schema: integer range: free",
    "deepseek-v4/schema: not: free",
    "deepseek-v4/required: only one of the two waits for a trigger",
    "deepseek-v4/required, one call: only one of the two waits for a trigger",
    "deepseek-v4/named: only one of the two waits for a trigger",
    "deepseek-v4/continue: thought, required: only one of the two waits for a trigger",
    "deepseek-v4/continue: answer, required: only one of the two waits for a trigger",
    "deepseek-v4/continue: thought and answer, required: only one of the two waits for a trigger",
    "deepseek-v4/continue: closed thought, required: only one of the two waits for a trigger",
    "nemo/schema: integer range: free",
    "nemo/schema: unanchored pattern: free",
    "nemo/schema: broken pattern: free",
    "nemo/schema: email format: free",
    "nemo/schema: allOf: free",
    "nemo/schema: not: free",
    "nemo/required: only one of the two waits for a trigger",
    "nemo/required, one call: only one of the two waits for a trigger",
    "nemo/named: only one of the two waits for a trigger",
    "nemo/continue: thought: 501",
    "nemo/continue: thought, required: 501",
    "nemo/continue: answer, required: only one of the two waits for a trigger",
    "nemo/continue: thought and answer: 501",
    "nemo/continue: thought and answer, required: 501",
    "nemo/continue: closed thought, required: 501",
    "minimax-m3/schema: integer range: free",
    "minimax-m3/schema: not: free",
    "minimax-m3/required: only one of the two waits for a trigger",
    "minimax-m3/required, one call: only one of the two waits for a trigger",
    "minimax-m3/named: only one of the two waits for a trigger",
    "minimax-m3/continue: thought, required: only one of the two waits for a trigger",
    "minimax-m3/continue: answer, required: only one of the two waits for a trigger",
    "minimax-m3/continue: thought and answer, required: only one of the two waits for a trigger",
    "minimax-m3/continue: closed thought, required: only one of the two waits for a trigger",
    "ling-3/schema: integer range: free",
    "ling-3/required: only one of the two waits for a trigger",
    "ling-3/required, one call: only one of the two waits for a trigger",
    "ling-3/named: only one of the two waits for a trigger",
    "ling-3/continue: thought, required: only one of the two waits for a trigger",
    "ling-3/continue: answer, required: only one of the two waits for a trigger",
    "ling-3/continue: thought and answer, required: only one of the two waits for a trigger",
    "ling-3/continue: closed thought, required: only one of the two waits for a trigger",
    "kimi-k2/schema: integer range: free",
    "kimi-k2/schema: unanchored pattern: free",
    "kimi-k2/schema: broken pattern: free",
    "kimi-k2/schema: email format: free",
    "kimi-k2/schema: allOf: free",
    "kimi-k2/schema: not: free",
    "kimi-k2/required: only one of the two waits for a trigger",
    "kimi-k2/required, one call: only one of the two waits for a trigger",
    "kimi-k2/named: only one of the two waits for a trigger",
    "kimi-k2/continue: thought, required: only one of the two waits for a trigger",
    "kimi-k2/continue: answer, required: only one of the two waits for a trigger",
    "kimi-k2/continue: thought and answer, required: only one of the two waits for a trigger",
    "kimi-k2/continue: closed thought, required: only one of the two waits for a trigger",
    "mistral-small-3.2/schema: integer range: free",
    "mistral-small-3.2/schema: unanchored pattern: free",
    "mistral-small-3.2/schema: broken pattern: free",
    "mistral-small-3.2/schema: email format: free",
    "mistral-small-3.2/schema: allOf: free",
    "mistral-small-3.2/schema: not: free",
    "mistral-small-3.2/required: only one of the two waits for a trigger",
    "mistral-small-3.2/required, one call: only one of the two waits for a trigger",
    "mistral-small-3.2/named: only one of the two waits for a trigger",
    "mistral-small-3.2/continue: thought: 501",
    "mistral-small-3.2/continue: thought, required: 501",
    "mistral-small-3.2/continue: answer, required: only one of the two waits for a trigger",
    "mistral-small-3.2/continue: thought and answer: 501",
    "mistral-small-3.2/continue: thought and answer, required: 501",
    "mistral-small-3.2/continue: closed thought, required: 501",
    "lfm2.5/required: only one of the two waits for a trigger",
    "lfm2.5/required, one call: only one of the two waits for a trigger",
    "lfm2.5/named: only one of the two waits for a trigger",
    "lfm2.5/continue: thought, required: only one of the two waits for a trigger",
    "lfm2.5/continue: answer, required: only one of the two waits for a trigger",
    "lfm2.5/continue: thought and answer, required: only one of the two waits for a trigger",
    "lfm2.5/continue: closed thought, required: only one of the two waits for a trigger",
    "lfm2/required: only one of the two waits for a trigger",
    "lfm2/required, one call: only one of the two waits for a trigger",
    "lfm2/named: only one of the two waits for a trigger",
    "lfm2/continue: thought: 501",
    "lfm2/continue: thought, required: 501",
    "lfm2/continue: answer, required: only one of the two waits for a trigger",
    "lfm2/continue: thought and answer: 501",
    "lfm2/continue: thought and answer, required: 501",
    "lfm2/continue: closed thought, required: 501",
    "apriel-1.5/schema: integer range: free",
    "apriel-1.5/schema: unanchored pattern: free",
    "apriel-1.5/schema: broken pattern: free",
    "apriel-1.5/schema: email format: free",
    "apriel-1.5/schema: allOf: free",
    "apriel-1.5/schema: not: free",
    "apriel-1.5/required: only one of the two waits for a trigger",
    "apriel-1.5/required, one call: only one of the two waits for a trigger",
    "apriel-1.5/named: only one of the two waits for a trigger",
    "apriel-1.5/continue: thought: 501",
    "apriel-1.5/continue: thought, required: 501",
    "apriel-1.5/continue: answer, required: only one of the two waits for a trigger",
    "apriel-1.5/continue: thought and answer: 501",
    "apriel-1.5/continue: thought and answer, required: 501",
    "apriel-1.5/continue: closed thought, required: 501",
    "apriel-1.6/schema: integer range: free",
    "apriel-1.6/schema: unanchored pattern: free",
    "apriel-1.6/schema: broken pattern: free",
    "apriel-1.6/schema: email format: free",
    "apriel-1.6/schema: allOf: free",
    "apriel-1.6/schema: not: free",
    "apriel-1.6/required: only one of the two waits for a trigger",
    "apriel-1.6/required, one call: only one of the two waits for a trigger",
    "apriel-1.6/named: only one of the two waits for a trigger",
    "apriel-1.6/continue: thought: 501",
    "apriel-1.6/continue: thought, required: 501",
    "apriel-1.6/continue: answer, required: only one of the two waits for a trigger",
    "apriel-1.6/continue: thought and answer: 501",
    "apriel-1.6/continue: thought and answer, required: 501",
    "apriel-1.6/continue: closed thought, required: 501",
    "nemotron-nano-v2/schema: integer range: free",
    "nemotron-nano-v2/schema: unanchored pattern: free",
    "nemotron-nano-v2/schema: broken pattern: free",
    "nemotron-nano-v2/schema: email format: free",
    "nemotron-nano-v2/schema: allOf: free",
    "nemotron-nano-v2/schema: not: free",
    "nemotron-nano-v2/required: only one of the two waits for a trigger",
    "nemotron-nano-v2/required, one call: only one of the two waits for a trigger",
    "nemotron-nano-v2/named: only one of the two waits for a trigger",
    "nemotron-nano-v2/continue: thought, required: only one of the two waits for a trigger",
    "nemotron-nano-v2/continue: answer, required: only one of the two waits for a trigger",
    "nemotron-nano-v2/continue: thought and answer, required: only one of the two waits for a trigger",
    "nemotron-nano-v2/continue: closed thought, required: only one of the two waits for a trigger",
    "minimax-m1/schema: integer range: free",
    "minimax-m1/schema: unanchored pattern: free",
    "minimax-m1/schema: broken pattern: free",
    "minimax-m1/schema: email format: free",
    "minimax-m1/schema: allOf: free",
    "minimax-m1/schema: not: free",
    "minimax-m1/required: only one of the two waits for a trigger",
    "minimax-m1/required, one call: only one of the two waits for a trigger",
    "minimax-m1/named: only one of the two waits for a trigger",
    "minimax-m1/continue: thought: 501",
    "minimax-m1/continue: thought, required: 501",
    "minimax-m1/continue: answer, required: only one of the two waits for a trigger",
    "minimax-m1/continue: thought and answer: 501",
    "minimax-m1/continue: thought and answer, required: 501",
    "minimax-m1/continue: closed thought, required: 501",
    "gigachat3/schema: integer range: free",
    "gigachat3/schema: unanchored pattern: free",
    "gigachat3/schema: broken pattern: free",
    "gigachat3/schema: email format: free",
    "gigachat3/schema: allOf: free",
    "gigachat3/schema: not: free",
    "gigachat3/required: only one of the two waits for a trigger",
    "gigachat3/required, one call: only one of the two waits for a trigger",
    "gigachat3/named: only one of the two waits for a trigger",
    "gigachat3/continue: thought: 501",
    "gigachat3/continue: thought, required: 501",
    "gigachat3/continue: answer, required: only one of the two waits for a trigger",
    "gigachat3/continue: thought and answer: 501",
    "gigachat3/continue: thought and answer, required: 501",
    "gigachat3/continue: closed thought, required: 501",
    "gigachat3_1/schema: integer range: free",
    "gigachat3_1/schema: unanchored pattern: free",
    "gigachat3_1/schema: broken pattern: free",
    "gigachat3_1/schema: email format: free",
    "gigachat3_1/schema: allOf: free",
    "gigachat3_1/schema: not: free",
    "gigachat3_1/required: only one of the two waits for a trigger",
    "gigachat3_1/required, one call: only one of the two waits for a trigger",
    "gigachat3_1/named: only one of the two waits for a trigger",
    "gigachat3_1/continue: thought: 501",
    "gigachat3_1/continue: thought, required: 501",
    "gigachat3_1/continue: answer, required: only one of the two waits for a trigger",
    "gigachat3_1/continue: thought and answer: 501",
    "gigachat3_1/continue: thought and answer, required: 501",
    "gigachat3_1/continue: closed thought, required: 501",
    "apertus/schema: integer range: free",
    "apertus/schema: unanchored pattern: free",
    "apertus/schema: broken pattern: free",
    "apertus/schema: email format: free",
    "apertus/schema: allOf: free",
    "apertus/schema: not: free",
    "apertus/required: only one of the two waits for a trigger",
    "apertus/required, one call: only one of the two waits for a trigger",
    "apertus/named: only one of the two waits for a trigger",
    "apertus/continue: thought: 501",
    "apertus/continue: thought, required: 501",
    "apertus/continue: answer, required: only one of the two waits for a trigger",
    "apertus/continue: thought and answer: 501",
    "apertus/continue: thought and answer, required: 501",
    "apertus/continue: closed thought, required: 501",
    "apertus1_5/schema: integer range: free",
    "apertus1_5/schema: unanchored pattern: free",
    "apertus1_5/schema: broken pattern: free",
    "apertus1_5/schema: email format: free",
    "apertus1_5/schema: allOf: free",
    "apertus1_5/schema: not: free",
    "apertus1_5/required: only one of the two waits for a trigger",
    "apertus1_5/required, one call: only one of the two waits for a trigger",
    "apertus1_5/named: only one of the two waits for a trigger",
    "apertus1_5/continue: thought, required: only one of the two waits for a trigger",
    "apertus1_5/continue: answer, required: only one of the two waits for a trigger",
    "apertus1_5/continue: thought and answer, required: only one of the two waits for a trigger",
    "apertus1_5/continue: closed thought, required: only one of the two waits for a trigger",
    "olala/schema: integer range: free",
    "olala/schema: unanchored pattern: free",
    "olala/schema: broken pattern: free",
    "olala/schema: email format: free",
    "olala/schema: allOf: free",
    "olala/schema: not: free",
    "olala/named: \"<|channel_end|><|channel_start|>tools<|content|><toolcalls><call id=\\\"\\\"><name>\": only theirs takes 'g'",
    "minicpm5/schema: integer range: free",
    "minicpm5/schema: not: free",
    "minicpm5/required: only one of the two waits for a trigger",
    "minicpm5/required, one call: only one of the two waits for a trigger",
    "minicpm5/named: only one of the two waits for a trigger",
    "minicpm5/continue: thought, required: only one of the two waits for a trigger",
    "minicpm5/continue: answer, required: only one of the two waits for a trigger",
    "minicpm5/continue: thought and answer, required: only one of the two waits for a trigger",
    "minicpm5/continue: closed thought, required: only one of the two waits for a trigger",
    "solar/schema: integer range: free",
    "solar/schema: unanchored pattern: free",
    "solar/schema: broken pattern: free",
    "solar/schema: email format: free",
    "solar/schema: allOf: free",
    "solar/schema: not: free",
    "solar/required: only one of the two waits for a trigger",
    "solar/required, one call: only one of the two waits for a trigger",
    "solar/named: only one of the two waits for a trigger",
    "solar/continue: thought: 501",
    "solar/continue: thought, required: 501",
    "solar/continue: answer, required: only one of the two waits for a trigger",
    "solar/continue: thought and answer: 501",
    "solar/continue: thought and answer, required: 501",
    "solar/continue: closed thought, required: 501",
    "functionary-v3.1/schema: integer range: free",
    "functionary-v3.1/schema: unanchored pattern: free",
    "functionary-v3.1/schema: broken pattern: free",
    "functionary-v3.1/schema: email format: free",
    "functionary-v3.1/schema: allOf: free",
    "functionary-v3.1/schema: not: free",
    "functionary-v3.1/required: only one of the two waits for a trigger",
    "functionary-v3.1/required, one call: only one of the two waits for a trigger",
    "functionary-v3.1/named: only one of the two waits for a trigger",
    "functionary-v3.1/continue: thought: 501",
    "functionary-v3.1/continue: thought, required: 501",
    "functionary-v3.1/continue: answer, required: only one of the two waits for a trigger",
    "functionary-v3.1/continue: thought and answer: 501",
    "functionary-v3.1/continue: thought and answer, required: 501",
    "functionary-v3.1/continue: closed thought, required: 501",
];

/// The bundled templates llama-server renders and constrains, and this
/// server refuses with a 400 before any grammar: the deviation
/// `docs/CLI.md` lists (#522).
const UNRENDERED: &[(&str, &str)] = &[
    (
        "CohereForAI-c4ai-command-r-plus-tool_use",
        "+ operator on unsupported types string and undefined",
    ),
    (
        "fireworks-ai-llama-3-firefunction-v2",
        "+ operator on unsupported types string and undefined",
    ),
];

/// Text-to-speech templates, which neither side renders for a chat.
const BOTH_REFUSE: &[&str] = &[
    "MiniMaxAI-MiniMax-Music3-tts",
    "Zyphra-ZONOS3-Mini-tts",
    "hexgrad-Kokoro-82M-tts",
    "n4ze3m-tiny-voca-tts",
];

/// The bundled templates whose `auto` calls llama-server constrains and
/// this server does not. `docs/API.md` says why, by family.
const FREE: &[&str] = &[
    "ByteDance-Seed-OSS",
    "Cohere2MoE",
    "CohereForAI-c4ai-command-r7b-12-2024-tool_use",
    "IFM-K2-Horizon",
    "Kimi-K3",
    "deepseek-ai-DeepSeek-R1-Distill-Qwen-32B",
    "deepseek-ai-DeepSeek-V3.1",
    "llama-cpp-deepseek-r1",
    "llm-jp-llm-jp-4.1-8b-thinking",
    "meetkai-functionary-medium-v3.2",
    "muse-glimmer",
    "muse-spark",
    "tencent-Hy3",
    "thinkingmachines-Inkling-2-Small",
    "thinkingmachines-Inkling",
];

/// gpt-oss's grammar after each reply llama.cpp continues. This server
/// refuses to write those prompts (`crate::continuation`), so they are
/// given as the pin writes them.
///
/// Sabotage: in `Compiled::start`, feed the turn's opener alone; red.
#[test]
fn a_gpt_oss_call_is_held_to_where_a_continued_reply_stands() {
    let spec: Value = serde_json::from_str(REQUESTS).unwrap();
    let source = include_str!("../tests/llama_grammars/openai-gpt-oss-120b.jinja");
    let golden: Value = serde_json::from_str(include_str!(
        "../tests/llama_grammars/openai-gpt-oss-120b.json"
    ))
    .unwrap();
    let template = PromptTemplate::as_served(source, "<s>", "</s>", Map::new());
    let (mut alike, mut refused) = (0, 0);
    for request in spec["requests"].as_array().unwrap() {
        let case = request["name"].as_str().unwrap();
        if request.get("assistant").is_none() {
            continue;
        }
        let mut body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": spec["tools"],
        });
        if let Some(choice) = request.get("tool_choice") {
            body["tool_choice"] = choice.clone();
        }
        let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        let theirs = &golden[case];
        let prompt = theirs["prompt"].as_str().unwrap();
        match sampled_under(&request, &template, prompt) {
            Outcome::Grammar(ours) => {
                compare(&ours, theirs).unwrap_or_else(|e| panic!("{case}: {e}"));
                alike += 1;
            }
            Outcome::Refused => {
                assert!(!takes_its_prompt(theirs), "{case}");
                refused += 1;
            }
            other => panic!("{case}: {other:?}"),
        }
    }
    // An answer that has begun cannot be followed by a forced call.
    assert_eq!((alike, refused), (5, 3));
}

/// Every template llama.cpp bundles, from `scripts/oracle.sh`'s
/// grammars: constrained as llama-server constrains it, in [`FREE`], free
/// on both sides, in [`UNRENDERED`], or refused by both.
#[test]
#[ignore = "needs FRINK_LLAMA_GRAMMARS, the grammars scripts/oracle.sh records from the pin"]
fn census() {
    let dir = std::path::PathBuf::from(
        std::env::var("FRINK_LLAMA_GRAMMARS").expect("FRINK_LLAMA_GRAMMARS: a directory"),
    );
    let spec: Value = serde_json::from_str(REQUESTS).unwrap();
    let (mut same, mut free, mut wrong) = (0, Vec::new(), Vec::new());
    let (mut unrendered, mut both_refuse) = (Vec::new(), Vec::new());
    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "jinja"))
        .collect();
    paths.sort();
    assert!(!paths.is_empty(), "no templates in {}", dir.display());
    for path in &paths {
        let name = path.file_stem().unwrap().to_str().unwrap();
        let source = std::fs::read_to_string(path).unwrap();
        let golden: Value =
            serde_json::from_str(&std::fs::read_to_string(path.with_extension("json")).unwrap())
                .unwrap();
        for request in &spec["requests"].as_array().unwrap()[..3] {
            let case = request["name"].as_str().unwrap();
            let theirs = &golden[case];
            let constrains = theirs["grammar"].as_str().is_some_and(|g| !g.is_empty());
            match (frink(&source, &spec, request), constrains) {
                (Outcome::Free, false) => {}
                (Outcome::Free, true) => free.push(name.to_string()),
                (Outcome::Unserved(_, error), true) => unrendered.push((name.to_string(), error)),
                (Outcome::Unserved(..), false) if theirs["error"].is_string() => {
                    both_refuse.push(name.to_string())
                }
                (Outcome::Unserved(status, error), false) => {
                    wrong.push(format!("{name}/{case}: {status}, {error}"))
                }
                (Outcome::Refused, _) => wrong.push(format!("{name}/{case}: a 400")),
                (Outcome::Grammar(g), _) => match compare(&g, theirs) {
                    Ok(()) => same += 1,
                    Err(line) => wrong.push(format!("{name}/{case}: {line}")),
                },
            }
        }
    }
    free.dedup();
    unrendered.dedup();
    both_refuse.dedup();
    println!("{same} requests constrained alike; free here: {free:#?}");
    println!("both refuse: {both_refuse:#?}; refused here alone: {unrendered:#?}");
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert_eq!(free, FREE, "{free:#?}");
    assert_eq!(both_refuse, BOTH_REFUSE, "{both_refuse:#?}");
    let rows: Vec<&str> = unrendered.iter().map(|(name, _)| name.as_str()).collect();
    let expected: Vec<&str> = UNRENDERED.iter().map(|(name, _)| *name).collect();
    assert_eq!(rows, expected, "{unrendered:#?}");
    for ((name, error), (_, reason)) in unrendered.iter().zip(UNRENDERED) {
        assert!(error.contains(reason), "{name}: {error}");
    }
}
