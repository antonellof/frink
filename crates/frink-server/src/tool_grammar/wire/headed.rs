//! A call whose head is not JSON: Kimi K2's id, which names the tool, and
//! Mistral Small 3.2's name and id. The arguments after it are JSON.
//!
//! Every literal here comes from [`crate::policy::parser::kimi`] and
//! [`crate::policy::parser::mistral_small`], which read the calls back.

use frink_models::grammar::json_schema::GrammarBuilder;
use frink_models::grammar::LazyTriggers;

use super::{auto_trigger, block, parameters, trigger, Turn};
use crate::policy::parser::{functionary, kimi, ministral3, mistral_small, solar, ToolCallFormat};
use crate::tool_grammar::exclude::text_until;
use crate::tool_grammar::{escape, schema_refused, ToolSpec};
use crate::ApiError;

/// The rule of an id that may be any text.
const CALL_ID: &str = "call-id";

/// What a family writes around a call's name and arguments.
struct Spelling {
    /// Around all the calls. It comes with the trigger where it is not
    /// empty.
    section: (&'static str, &'static str),
    open: &'static str,
    /// Before the name: GBNF.
    lead: String,
    /// From the name to the arguments, and after them: GBNF.
    to_args: String,
    tail: String,
    /// Between two calls, and after the last: GBNF.
    between: &'static str,
    end: String,
}

/// Kimi K2: `p.repeat(CALL_BEGIN + tool_choice, …) + p.optional(SECTION_END)`
/// (`common/parsers/kimi-k2.cpp`). The section's opener comes before the
/// trigger, in the free text. Mistral Small 3.2: the rule
/// `common/chat-auto-parser-generator.cpp` derives.
pub(super) fn headed_root(
    builder: &mut GrammarBuilder,
    format: ToolCallFormat,
    tools: &[ToolSpec<'_>],
    turn: Turn<'_>,
) -> Result<(String, LazyTriggers), ApiError> {
    let how = match format {
        ToolCallFormat::MistralSmall32 => {
            let args = ministral3::ARGS;
            let id = text_until(builder, CALL_ID, &[(args, "")], false)?;
            let args = escape(args);
            Spelling {
                section: ("", ""),
                open: ministral3::CALL_OPEN,
                lead: String::new(),
                to_args: format!(
                    r#"("{}" {id} | "{args}") space"#,
                    escape(mistral_small::CALL_ID)
                ),
                tail: "space".to_string(),
                between: "space",
                end: String::new(),
            }
        }
        ToolCallFormat::FunctionaryV31 => Spelling {
            section: ("", ""),
            open: functionary::CALL_OPEN,
            lead: String::new(),
            to_args: format!(r#""{}" space"#, functionary::ARGS),
            tail: format!(r#""{}""#, functionary::CALL_CLOSE),
            between: "space",
            end: String::new(),
        },
        ToolCallFormat::Solar => Spelling {
            section: (solar::SECTION_OPEN, solar::SECTION_CLOSE),
            open: solar::CALL_OPEN,
            lead: format!(r#"[^<]+ "{}" "#, escape(solar::NAME)),
            to_args: format!(r#""{}" space"#, escape(solar::ARGS)),
            tail: format!(r#""{}""#, escape(solar::CALL_CLOSE)),
            between: "space",
            end: String::new(),
        },
        _ => Spelling {
            section: ("", ""),
            open: kimi::CALL_OPEN,
            lead: format!(r#""{}" "#, escape(kimi::NAMESPACE)),
            to_args: format!(r#"":" [0-9]+ "{}""#, escape(kimi::ARGS)),
            tail: format!(r#""{}"?"#, escape(kimi::CALL_CLOSE)),
            between: "",
            end: format!(r#" "{}"?"#, escape(kimi::SECTION_CLOSE)),
        },
    };
    let mut alternatives = Vec::with_capacity(tools.len());
    for tool in tools {
        let args = builder
            .add_schema_value(&format!("tool-{}-args", tool.name), parameters(tool))
            .map_err(|e| schema_refused(tool.name, &e))?;
        let body = format!(
            r#"{}"{}" {} {args} {}"#,
            how.lead,
            escape(tool.name),
            how.to_args,
            how.tail,
        );
        alternatives.push(builder.add_rule(&format!("tool-{}-call", tool.name), &body));
    }
    let call = builder.add_rule("tool-call", &alternatives.join(" | "));
    let first = match how.section.0 {
        "" => how.open,
        section => section,
    };
    let triggers = if turn.forced {
        trigger(first)?
    } else {
        auto_trigger(first)?
    };
    // The trigger is the first call's opener, so there is always one.
    let one = format!(r#""{}" {call}"#, escape(how.open));
    let more = if turn.parallel && !turn.forced {
        format!(" ({} {one})*", how.between)
    } else {
        String::new()
    };
    let calls = format!("{one}{more}{}", how.end);
    let root = match how.section {
        ("", _) => calls,
        (open, close) => block(open, &format!("space {calls} space"), close),
    };
    Ok((root, triggers))
}
