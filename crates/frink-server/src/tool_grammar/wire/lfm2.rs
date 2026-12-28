//! LFM2's calls, written like Python in one list.
//!
//! The markers come from [`crate::policy::parser::lfm2`], which reads the
//! calls back. The rules are upstream's `python_style_tool_calls`
//! (`common/chat-peg-parser.cpp`): an argument the schema calls a string is
//! a quoted one, any other is any Python or JSON value, the arguments come
//! in any order, and none has to be there.

use frink_models::grammar::json_schema::GrammarBuilder;
use frink_models::grammar::LazyTriggers;
use serde_json::Value;

use super::{auto_trigger, check_key, object_expected, parameters, trigger, Turn};
use crate::policy::parser::lfm2::{CALL_CLOSE, CALL_OPEN};
use crate::tool_grammar::{escape, ToolSpec};
use crate::ApiError;

const ESCAPED: &str = r#"["\\/ bfnrt] | "u" [0-9a-fA-F]{4}"#;

pub(super) fn lfm2_root(
    builder: &mut GrammarBuilder,
    tools: &[ToolSpec<'_>],
    turn: Turn<'_>,
) -> Result<(String, LazyTriggers), ApiError> {
    let double = format!(r#""\"" ( [^"\\] | "\\" ( {ESCAPED} ) )* "\"""#);
    let single = format!(
        r#""'" ( [^'\\] | "\\" ( {} ) )* "'""#,
        ESCAPED.replacen('"', "'", 1)
    );
    let string = builder.add_rule("python-string", &format!("{double} | {single}"));
    let number = r#""-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? (("e" | "E") [+-]? [0-9]+)?"#;
    let number = builder.add_rule("python-number", number);
    // The two refer to each other, so one is named before it is there.
    let value = "python-value";
    let member = format!(r#"{string} space ":" space {value}"#);
    let dict = builder.add_rule(
        "python-dict",
        &format!(r#""{{" space ("}}" | {member} (space "," space {member})* space "}}") space"#),
    );
    let array = builder.add_rule(
        "python-array",
        &format!(r#""[" space ("]" | {value} ("," space {value})* space "]") space"#),
    );
    let words = r#""True" | "False" | "None" | "true" | "false" | "null""#;
    let body = format!("{dict} | {array} | {string} | {number} | {words}");
    let value = builder.add_rule(value, &body);

    let mut calls = Vec::with_capacity(tools.len() + 1);
    for tool in tools {
        let schema = parameters(tool);
        match schema.get("type").and_then(Value::as_str) {
            Some(kind) if turn.forced && kind != "object" => {
                return Err(object_expected(tool.name));
            }
            _ => {}
        }
        let mut arguments = Vec::new();
        for (key, declared) in schema
            .get("properties")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
        {
            check_key(tool.name, key)?;
            let text = declared.get("type").and_then(Value::as_str) == Some("string");
            let rule = if text { &string } else { &value };
            arguments.push(format!(r#""{}=" {rule}"#, escape(key)));
        }
        let arguments = arguments.join(" | ");
        let arguments = if arguments.is_empty() {
            "space".to_string()
        } else {
            format!(r#"space ({arguments}) ("," space ({arguments}))* space"#)
        };
        let body = format!(r#""{}(" {arguments} ")""#, escape(tool.name));
        calls.push(builder.add_rule(&format!("tool-{}-call", tool.name), &body));
    }
    if !turn.forced {
        let name = builder.add_rule("undeclared-name", "[a-zA-Z_] [a-zA-Z0-9_.]*");
        let argument = format!(r#"{name} "=" {value}"#);
        let body = format!(r#"{name} "(" space ({argument} ("," space {argument})*)? space ")""#);
        calls.push(builder.add_rule("undeclared-call", &body));
    }
    let call = builder.add_rule("tool-call", &calls.join(" | "));
    let more = if turn.parallel && !turn.forced {
        format!(r#" ("," space {call})*"#)
    } else {
        String::new()
    };
    let root = format!(
        r#""{}[" space {call}{more} space "]{}""#,
        escape(CALL_OPEN),
        escape(CALL_CLOSE)
    );
    let triggers = if turn.forced {
        trigger(CALL_OPEN)?
    } else {
        auto_trigger(CALL_OPEN)?
    };
    Ok((root, triggers))
}
