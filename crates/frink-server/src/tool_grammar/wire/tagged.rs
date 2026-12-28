//! The tagged families' call under `tool_choice: "auto"`, as llama.cpp's
//! generator writes one (`build_tool_parser_tag_tagged`,
//! `common/chat-auto-parser-generator.cpp`; DeepSeek's own is
//! `common/parsers/deepseek.cpp`): a tag, the tool's name, one element per
//! argument.
//!
//! # The template says what is between the tags
//!
//! Two templates of one family lay the same tags out differently: GLM-4.6
//! writes a newline after each, GLM-4.7 none. The grammar holds the model
//! to the literal text, so that text is read off a call the template
//! renders ([`Framing::of`]), as upstream's analysis does. The tags are
//! still [`Markers`]', which is what the reader looks for.
//!
//! # What an argument may hold
//!
//! One that may be a string is free text up to its closing tag, so a
//! string's `enum`, `pattern` or length is not enforced, as in llama.cpp.
//! Every other one is the JSON of its schema. The required ones come first,
//! in the schema's order, then the optional ones in any order and any
//! number of times.

use frink_models::grammar::json_schema::GrammarBuilder;
use frink_models::grammar::LazyTriggers;

use super::{auto_trigger, check_key, parameters};
use crate::policy::parser::tool_call::{Markers, NameStyle};
use crate::policy::parser::value_types::{arguments, Types};
use crate::policy::parser::ToolCallFormat;
use crate::tool_grammar::exclude::text_until;
use crate::tool_grammar::{escape, internal, schema_refused, ToolSpec};
use crate::ApiError;

const ARG_TEXT: &str = "arg-text";

/// How a turn repeats its calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Repeat {
    /// Each in a block of its own.
    Blocks,
    /// All in one block, with this rule between two.
    Within(&'static str),
}

/// The literal text of one template's call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::tool_grammar) struct Framing {
    open: String,
    /// Before the tool's name, and after it.
    name: (String, String),
    /// Whether space may follow the name.
    space_after_name: bool,
    /// Before an argument's name.
    key: String,
    /// Between an argument's name and its value, for one that may be a
    /// string and for any other.
    value: (String, String),
    value_close: String,
    /// Closes the element that names the call, where there is one.
    invoke_close: String,
    close: String,
    repeat: Repeat,
}

impl Framing {
    /// `call` is what the template renders for one call of `tool` with the
    /// string arguments `args`, name and value.
    pub(in crate::tool_grammar) fn of(
        format: ToolCallFormat,
        source: &str,
        call: &str,
        tool: &str,
        args: [(&str, &str); 2],
    ) -> Option<Self> {
        let Markers {
            open,
            close,
            invoke,
            param: Some(param),
            ..
        } = format.markers()
        else {
            return None;
        };
        // Ling 3.0's layout is GLM's and its rule is not
        // (`common/parsers/ling3.cpp`).
        if source.contains("<role>ASSISTANT</role>") {
            return None;
        }
        let call = &call[call.find(open)?..];
        if matches!(
            format,
            ToolCallFormat::DeepSeekV32 | ToolCallFormat::DeepSeekV4
        ) {
            // Upstream's rule for it is written out, not measured: the
            // newlines its template writes are the `space` between tags.
            let invoke = invoke?;
            let typed = |string: bool| format!("\" string=\"{string}\">");
            return Some(Framing {
                open: open.to_string(),
                name: (format!("{} name=\"", invoke.open), "\">\n".to_string()),
                space_after_name: false,
                key: format!("{} name=\"", param.open),
                value: (typed(true), typed(false)),
                value_close: param.close.to_string(),
                invoke_close: invoke.close.to_string(),
                close: close.to_string(),
                repeat: Repeat::Within("space"),
            });
        }
        let (lead, rest) = call.split_once(tool)?;
        let at = match invoke {
            Some(tag) => lead.find(tag.open)?,
            None => open.len(),
        };
        let (block_open, name_open) = lead.split_at(at);
        let (name_close, rest) = rest.split_once(param.open)?;
        let (key_open, rest) = rest.split_once(args[0].0)?;
        let (value_open, rest) = rest.split_once(args[0].1)?;
        let (value_close, rest) = rest.split_once(param.open)?;
        // Poolside's model writes no newline after the tag, whatever the
        // template shows (`chat-diff-analyzer.cpp`, "Laguna").
        let value_close = if source.contains("laguna_glm_thinking") {
            value_close.trim()
        } else {
            value_close
        };
        let whole = |text: &str| match param.name {
            NameStyle::Paired {
                key_close,
                value_open,
            } => text.starts_with(key_close) && text.ends_with(value_open),
            _ => text == "\">",
        };
        if !whole(value_open) || !value_close.starts_with(param.close) {
            return None;
        }
        let (_, tail) = rest.split_once(param.close)?;
        let (tail, _) = tail.split_once(close)?;
        let invoke_close = match invoke {
            Some(tag) => &tail[tail.find(tag.close)?..],
            None => "",
        };
        Some(Framing {
            open: block_open.to_string(),
            name: (name_open.to_string(), name_close.to_string()),
            space_after_name: true,
            key: format!("{}{key_open}", param.open),
            value: (value_open.to_string(), value_open.to_string()),
            value_close: value_close.to_string(),
            invoke_close: invoke_close.to_string(),
            close: close.to_string(),
            // Upstream's default for calls that share a block, though no
            // template writes it.
            repeat: match invoke {
                Some(_) => Repeat::Within(r#"", ""#),
                None => Repeat::Blocks,
            },
        })
    }
}

fn literal(text: &str) -> String {
    format!(r#""{}""#, escape(text))
}

pub(super) fn tagged_root(
    builder: &mut GrammarBuilder,
    framing: Option<&Framing>,
    tools: &[ToolSpec<'_>],
    parallel: bool,
) -> Result<(String, LazyTriggers), ApiError> {
    let Some(framing) = framing else {
        return Err(internal(
            "a tagged call has no grammar before its template is measured".to_string(),
        ));
    };
    // First: the automaton's states name each other.
    text_until(builder, ARG_TEXT, &[(&framing.value_close, "")], false)?;

    let mut calls = Vec::with_capacity(tools.len());
    for (i, tool) in tools.iter().enumerate() {
        let schema = parameters(tool);
        let (mut required, mut optional) = (Vec::new(), Vec::new());
        for (n, (key, property, needed)) in arguments(schema).into_iter().enumerate() {
            check_key(tool.name, key)?;
            let (between, value) = if Types::of(property, schema).may_be_string() {
                (&framing.value.0, ARG_TEXT.to_string())
            } else {
                let json = builder
                    .add_schema_value_in(&format!("tool-{i}-arg-{n}-schema"), property, schema)
                    .map_err(|e| schema_refused(tool.name, &e))?;
                let value = format!("{json} {}", literal(&framing.value_close));
                (&framing.value.1, value)
            };
            let open = literal(&format!("{}{key}{between}", framing.key));
            let rule = builder.add_rule(&format!("tool-{i}-arg-{n}"), &format!("{open} {value}"));
            if needed { &mut required } else { &mut optional }.push(rule);
        }
        let (before, after) = &framing.name;
        let mut body = vec![literal(&format!("{before}{}{after}", tool.name))];
        if framing.space_after_name {
            body.push("space".to_string());
        }
        if !required.is_empty() {
            body.push(required.join(" space "));
        }
        if !optional.is_empty() {
            body.push(format!("(space ({}))*", optional.join(" | ")));
        }
        if !framing.invoke_close.is_empty() {
            body.push(format!("space {}", literal(&framing.invoke_close)));
        }
        calls.push(builder.add_rule(&format!("tool-{i}"), &body.join(" ")));
    }
    let any = builder.add_rule("tool-any", &calls.join(" | "));
    let (open, close) = (literal(&framing.open), literal(&framing.close));
    let root = match framing.repeat {
        Repeat::Blocks => {
            let block =
                builder.add_rule("tool-block", &format!("{open} space {any} space {close}"));
            let more = format!("(space {block})* ");
            format!("{block} {}space", if parallel { &more } else { "" })
        }
        Repeat::Within(separator) => {
            let more = format!("({separator} {any})* ");
            let more = if parallel { &more } else { "" };
            format!("{open} space {any} {more}space {close}")
        }
    };
    Ok((root, auto_trigger(&framing.open)?))
}
