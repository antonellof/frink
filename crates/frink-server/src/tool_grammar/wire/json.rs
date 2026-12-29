//! The families whose payload is a JSON object: hermes/qwen2.5 and
//! mistral behind a marker, llama 3 behind none.
//!
//! Their arguments are the tool's `parameters` schema run straight
//! through the JSON Schema converter, because the wire spelling of a
//! value and the schema's own spelling of it are the same thing here.

use frink_models::grammar::json_schema::GrammarBuilder;
use frink_models::grammar::LazyTriggers;

use super::{auto_trigger, block, parameters, trigger, Turn};
use crate::policy::parser::json_list::Wrapper;
use crate::policy::parser::ToolCallFormat;
use crate::tool_grammar::{internal, schema_refused, ToolSpec};
use crate::ApiError;

/// `OPEN {"name": …, "arguments": …} CLOSE`, the shape whose payload is
/// a JSON object.
pub(super) fn json_root(
    builder: &mut GrammarBuilder,
    format: ToolCallFormat,
    tools: &[ToolSpec<'_>],
    array: bool,
) -> Result<(String, LazyTriggers), ApiError> {
    let markers = format.markers();
    let call = call_rule(builder, tools, spelling(format))?;
    let payload = if array {
        builder.add_rule("tool-call-list", &format!(r#""[" space {call} space "]""#))
    } else {
        call
    };
    let (open, body) = match format {
        // Its reader takes the call only right after the opener.
        ToolCallFormat::JsonList(wrapper) if wrapper.is_one_call() => {
            (wrapper.auto_open(), payload)
        }
        _ => (markers.open, format!("space {payload} space")),
    };
    Ok((block(open, &body, markers.close), trigger(open)?))
}

/// The marker a Hermes turn's lazy grammar waits for: the block opener
/// with the newline every such template writes after it, which is where
/// upstream's template analysis ends the marker.
pub(in crate::tool_grammar) const HERMES_AUTO_OPEN: &str = "<tool_call>\n";

/// Hermes blocks under `tool_choice: "auto"`, as
/// `common_chat_peg_builder::standard_json_tools` writes them
/// (`common/chat-peg-parser.cpp`) inside
/// `one_or_more(tools + space)` (`common/chat-auto-parser-generator.cpp`):
/// a block holds one call, or several with commas between them when
/// `parallel`, and blocks repeat either way.
pub(super) fn hermes_auto_root(
    builder: &mut GrammarBuilder,
    tools: &[ToolSpec<'_>],
    parallel: bool,
) -> Result<(String, LazyTriggers), ApiError> {
    let calls = calls(builder, tools, &HERMES, parallel)?;
    let body = block(
        HERMES_AUTO_OPEN,
        &calls,
        ToolCallFormat::Qwen25.markers().close,
    );
    let one = builder.add_rule("tool-call-block", &body);
    Ok((
        // Upstream's two trigger rules, the block and the repeated one.
        format!("{one} | ({one}? space)+"),
        auto_trigger(HERMES_AUTO_OPEN)?,
    ))
}

/// The calls of a [`Wrapper`] under `tool_choice: "auto"`, by the same rule
/// upstream derives for Hermes: in an array where the template writes one,
/// and in one block where only Nemotron's may repeat.
pub(super) fn wrapped_auto_root(
    builder: &mut GrammarBuilder,
    wrapper: Wrapper,
    tools: &[ToolSpec<'_>],
    parallel: bool,
) -> Result<(String, LazyTriggers), ApiError> {
    let open = wrapper.auto_open();
    if wrapper.is_one_call() {
        let call = call_rule(builder, tools, &HERMES)?;
        return Ok((block(open, &call, ""), auto_trigger(open)?));
    }
    let spelling = spelling(ToolCallFormat::JsonList(wrapper));
    let calls = calls(builder, tools, spelling, parallel)?;
    let body = if wrapper.is_array() {
        format!(r#"space "[" {calls} "]" space"#)
    } else {
        calls
    };
    let close = wrapper.tags().1;
    let block = match wrapper.may_leave_out_the_closer() {
        true => block(open, &format!(r#"{body} "{close}"?"#), ""),
        false => block(open, &body, close),
    };
    let one = builder.add_rule("tool-call-block", &block);
    let root = if wrapper.repeats() {
        format!("{one} | ({one}? space)+")
    } else {
        one
    };
    Ok((root, auto_trigger(open)?))
}

/// An id: a JSON string or number, as `json_string` and `json_number` in
/// `common/peg-parser.cpp` spell them.
const CALL_ID: &str = r#""\"" ( [^"\\] | "\\" ( ["\\/ bfnrt] | "u" [0-9a-fA-F]{4} ) )* "\"" | "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? (("e" | "E") [+-]? [0-9]+)?"#;

/// Mistral Nemo's list under `tool_choice: "auto"`: `[TOOL_CALLS][{…}]`,
/// each call with the id its template writes.
pub(super) fn mistral_auto_root(
    builder: &mut GrammarBuilder,
    tools: &[ToolSpec<'_>],
    parallel: bool,
) -> Result<(String, LazyTriggers), ApiError> {
    let open = ToolCallFormat::Mistral.markers().open;
    let calls = calls(builder, tools, &MISTRAL, parallel)?;
    Ok((
        block(open, &format!(r#"space "[" {calls} "]" space"#), ""),
        auto_trigger(open)?,
    ))
}

/// Where a Llama 3.x call begins: upstream's two triggers
/// (`common/chat-auto-parser-generator.cpp`, for a template that writes no
/// marker). `<|python_tag|>` before one is the text's.
const LLAMA_NAME: &str = r#"\{\s*"name"\s*:"#;
const LLAMA_TYPE: &str = r#"{"type": "function","#;

/// Llama 3.x calls, bare JSON under every `tool_choice`: a forced turn
/// holds one and may not end before it.
pub(super) fn llama_root(
    builder: &mut GrammarBuilder,
    tools: &[ToolSpec<'_>],
    turn: Turn<'_>,
) -> Result<(String, LazyTriggers), ApiError> {
    let root = calls(builder, tools, &LLAMA, turn.parallel && !turn.forced)?;
    let triggers = LazyTriggers::new()
        .with_pattern(LLAMA_NAME)
        .and_then(|t| t.with_vocab_word(LLAMA_TYPE))
        .map_err(|e| internal(format!("tool-call trigger does not compile: {e}")))?;
    Ok((
        root,
        if turn.forced {
            triggers.mandatory()
        } else {
            triggers
        },
    ))
}

/// How a family spells its call object.
struct Spelling {
    /// What may stand before the name.
    lead: &'static str,
    /// The name's key.
    name: &'static str,
    /// The arguments' key, or `None` where the tool's name is that.
    arguments: Option<&'static str>,
    /// What may stand after the arguments.
    tail: &'static str,
}

const HERMES: Spelling = Spelling {
    lead: "",
    name: "name",
    arguments: Some("arguments"),
    tail: "",
};

const KEYED: Spelling = Spelling {
    lead: "",
    name: "name",
    arguments: None,
    tail: "",
};

/// As with [`MISTRAL`], the comma is not the id's.
const COHERE: Spelling = Spelling {
    lead: r#"("\"tool_call_id\"" space ":" space call-id)? space "," space "#,
    name: "tool_name",
    arguments: Some("parameters"),
    tail: "",
};

fn spelling(format: ToolCallFormat) -> &'static Spelling {
    match format {
        ToolCallFormat::JsonList(wrapper) if wrapper.is_keyed_by_name() => &KEYED,
        ToolCallFormat::JsonList(Wrapper::Cohere) => &COHERE,
        _ => &HERMES,
    }
}

/// The comma is not the id's: upstream's rule has one before an id that may
/// be left out (`standard_json_tools`, `common/chat-peg-parser.cpp`).
/// `call-id` is [`CALL_ID`].
const MISTRAL: Spelling = Spelling {
    lead: "",
    name: "name",
    arguments: Some("arguments"),
    tail: r#" "," space ("\"id\"" space ":" space call-id)? space"#,
};

const LLAMA: Spelling = Spelling {
    lead: r#"("\"type\"" space ":" space "\"function\"" space "," space)? "#,
    name: "name",
    arguments: Some("parameters"),
    tail: "",
};

/// One call, or with `parallel` several with commas between them.
fn calls(
    builder: &mut GrammarBuilder,
    tools: &[ToolSpec<'_>],
    spelling: &Spelling,
    parallel: bool,
) -> Result<String, ApiError> {
    let call = call_rule(builder, tools, spelling)?;
    let more = if parallel {
        format!(r#" (space "," space {call})*"#)
    } else {
        String::new()
    };
    Ok(format!("space {call}{more} space"))
}

/// `{"name": …, "arguments": …}` for any of `tools`.
fn call_rule(
    builder: &mut GrammarBuilder,
    tools: &[ToolSpec<'_>],
    Spelling {
        lead,
        name: name_key,
        arguments,
        tail,
    }: &Spelling,
) -> Result<String, ApiError> {
    if lead.contains("call-id") || tail.contains("call-id") {
        let id = builder.add_rule("call-id", CALL_ID);
        debug_assert_eq!(id, "call-id", "the spellings name this rule");
    }
    let mut alternatives = Vec::with_capacity(tools.len());
    for tool in tools {
        let args = builder
            .add_schema_value(&format!("tool-{}-args", tool.name), parameters(tool))
            .map_err(|e| schema_refused(tool.name, &e))?;
        let name = tool.name;
        let head = match arguments {
            Some(key) => {
                format!(
                    r#""\"{name_key}\"" space ":" space "\"{name}\"" space "," space "\"{key}\"""#
                )
            }
            None => format!(r#""\"{name}\"""#),
        };
        let body = format!(r#""{{" space {lead}{head} space ":" space {args} space{tail} "}}""#);
        alternatives.push(builder.add_rule(&format!("tool-{}-call", tool.name), &body));
    }

    Ok(builder.add_rule("tool-call", &alternatives.join(" | ")))
}
