//! How a template writes a thought: its two tags, with the whitespace
//! around them.
//!
//! A message continued inside or after its thought is written into the
//! prompt by hand (`crate::continuation`), and has to look as the template
//! would have written it: Qwen3's `<think>\n…\n</think>\n\n` is not
//! GLM 4.7's `<think>…</think>`. llama.cpp learns the tags from the
//! template (`common/chat-diff-analyzer.cpp`, `analyze_reasoning`): it
//! renders a turn with a thought and keeps the markers on both sides of
//! it, whitespace included. This is that analysis, with the two patches
//! upstream applies to its result, and the probe its Qwen3-Coder reader
//! uses instead (`common/parsers/qwen3-coder.cpp`). The render census holds
//! the prompts to libllama's.

use frink_models::chat_template::RenderOptions;
use serde_json::{json, Value};

const THOUGHT: &str = "REASON_PART I am thinking END_R";

/// One thinking block as the template writes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ThoughtTags {
    pub(crate) open: String,
    pub(crate) close: String,
    /// Whether the template uses the tags, as upstream's analysis finds
    /// it (`reasoning_mode` other than `NONE`). Without, the source only
    /// mentions them.
    pub(crate) used: bool,
}

impl ThoughtTags {
    /// The tags `source` puts around a thought, which are `open` and
    /// `close` but for whitespace. `None` if it never writes `open`.
    ///
    /// `render` adds the model's own tokens to the options it is given.
    pub(crate) fn of(
        source: &str,
        (open, close): (&str, &str),
        render: impl Fn(&[Value], RenderOptions) -> Option<String>,
    ) -> Option<Self> {
        if !source.contains(open) {
            return None;
        }
        let bare = ThoughtTags {
            open: open.to_string(),
            close: close.to_string(),
            used: true,
        };
        if crate::tool_grammar::auto::is_coder_template(source) {
            let off = asked(&render, false).unwrap_or_default();
            return Some(match off.ends_with(&format!("{open}{close}")) {
                true => bare,
                false => ThoughtTags {
                    open: format!("{open}\n"),
                    close: format!("\n{close}\n\n"),
                    used: true,
                },
            });
        }
        let (before, after) = learned(&render);
        // What is another family's marker is not this one's.
        let or_bare = |found: String, tag: &str| match found.trim() == tag {
            true => found,
            false => tag.to_string(),
        };
        // A Qwen or DeepSeek template that cuts a replayed thought off.
        let cut = source.contains("content.split('</think>')")
            && !source.contains("reasoning_content")
            && !source.contains("<SPECIAL_12>");
        let mut tags = ThoughtTags {
            used: cut || before.trim() == open || after.trim() == close,
            open: or_bare(before, open),
            close: or_bare(after, close),
        };
        // Laguna's template writes newlines that the model does not.
        if source.contains("laguna_glm_thinking") {
            tags = bare;
        // Nemotron Nano v2.
        } else if [
            "<SPECIAL_10>",
            "<SPECIAL_11>",
            "<SPECIAL_12>",
            "<TOOL_RESPONSE>",
        ]
        .iter()
        .all(|marker| source.contains(marker))
        {
            tags = ThoughtTags {
                open: format!("{open}\n"),
                close: close.to_string(),
                used: true,
            };
        }
        Some(tags)
    }
}

/// An empty thought as any template writes it, whatever its tags, or `None`
/// where llama.cpp learns no opener. What a message's text stands behind
/// when the message has no thought
/// (`common/chat-auto-parser-generator.cpp`).
pub(crate) fn empty_thought(
    source: &str,
    render: impl Fn(&[Value], RenderOptions) -> Option<String>,
) -> Option<(String, String)> {
    // Upstream's patch for Granite 3.3, whose block only its prompt names.
    if source.contains(
        "Write your thoughts between <think></think> and write your response between \
         <response></response>",
    ) {
        return Some(("<think>".to_string(), "</think>".to_string()));
    }
    Some(learned(&render)).filter(|(open, _)| !open.is_empty())
}

/// The markers around a thought, with their whitespace, by upstream's three
/// comparisons. Either can be empty.
fn learned(render: &impl Fn(&[Value], RenderOptions) -> Option<String>) -> (String, String) {
    let replayed = shown(render, false);
    let (mut before, mut after) = match &replayed {
        Some(text) => around_a_thought(text),
        None => Default::default(),
    };
    if before.is_empty() || after.is_empty() {
        let (on, off) = from_the_switch(render);
        before = if before.is_empty() { on } else { before };
        after = if after.is_empty() { off } else { after };
    }
    // A template may show a thought only beside a call. Upstream does
    // not keep the whitespace in front of that closer.
    if replayed.is_some_and(|text| !text.contains(THOUGHT)) {
        let beside_a_call = shown(render, true).filter(|text| text.contains(THOUGHT));
        if let Some(text) = beside_a_call {
            let (opener, closer) = around_a_thought(&text);
            before = if opener.is_empty() { before } else { opener };
            after = closer.trim_start().to_string();
        }
    }
    (before, after)
}

fn user() -> Value {
    json!({"role": "user", "content": "U_USER_MSG Hello END_U"})
}

/// The generation prompt's render, with thinking on or off.
fn asked(
    render: &impl Fn(&[Value], RenderOptions) -> Option<String>,
    thinking: bool,
) -> Option<String> {
    let opts = RenderOptions {
        add_generation_prompt: true,
        enable_thinking: Some(thinking),
        ..Default::default()
    };
    render(&[user()], opts)
}

/// A replayed turn with a thought, beside an answer or beside a call.
fn shown(
    render: &impl Fn(&[Value], RenderOptions) -> Option<String>,
    call: bool,
) -> Option<String> {
    let mut turn = json!({
        "role": "assistant",
        "content": "A_ASST_MSG I can help END_A",
        "reasoning_content": THOUGHT,
    });
    let mut opts = RenderOptions {
        add_generation_prompt: false,
        enable_thinking: Some(true),
        ..Default::default()
    };
    if call {
        turn["content"] = Value::Null;
        turn["tool_calls"] = json!([{
            "id": "call00001",
            "type": "function",
            "function": {"name": "foofoo", "arguments": "{\"first\":\"VVVV\"}"},
        }]);
        opts.tools = vec![json!({
            "type": "function",
            "function": {
                "name": "foofoo",
                "description": "Test function foo",
                "parameters": {
                    "type": "object",
                    "properties": {"first": {"type": "string"}},
                    "required": ["first"],
                },
            },
        })];
    }
    render(&[user(), turn], opts)
}

/// What `text` has around the thought (`compare_reasoning_presence`): a
/// marker and whitespace before, and whitespace, a marker and whitespace
/// after. Without one before, only what comes after counts, from its
/// marker on.
fn around_a_thought(text: &str) -> (String, String) {
    let mut delimited = None;
    for (at, _) in text.match_indices(THOUGHT) {
        let rest = &text[at + THOUGHT.len()..];
        let gap = rest.len() - rest.trim_start().len();
        let Some(marker) = leading_marker(&rest[gap..]) else {
            continue;
        };
        let after = &rest[gap + marker.len()..];
        let end = rest.len() - after.trim_start().len();
        if let Some(before) = trailing_marker(&text[..at]) {
            return (before.to_string(), rest[..end].to_string());
        }
        delimited.get_or_insert_with(|| (String::new(), rest[gap..end].to_string()));
    }
    delimited.unwrap_or_default()
}

/// The tags a template shows only in its generation prompt
/// (`compare_thinking_enabled`): what `enable_thinking` adds at the end
/// opens the block, what its absence adds there closes it.
fn from_the_switch(
    render: &impl Fn(&[Value], RenderOptions) -> Option<String>,
) -> (String, String) {
    let (Some(on), Some(off)) = (asked(render, true), asked(render, false)) else {
        return Default::default();
    };
    let added =
        |longer: &str, shorter: &str| longer.strip_prefix(shorter).unwrap_or_default().to_string();
    (added(&on, &off), added(&off, &on))
}

/// `<…>` or `[…]` at the start of `text`.
fn leading_marker(text: &str) -> Option<&str> {
    let close = match text.chars().next()? {
        '<' => '>',
        '[' => ']',
        _ => return None,
    };
    Some(&text[..=text.find(close)?])
}

/// A marker that ends `text`, with the whitespace after it: the longest, as
/// upstream looks for one from the left.
fn trailing_marker(text: &str) -> Option<&str> {
    let end = text.trim_end().len();
    let opened = |(at, _): &(usize, char)| leading_marker(&text[*at..end]) == Some(&text[*at..end]);
    let (at, _) = text[..end].char_indices().find(opened)?;
    Some(&text[at..])
}

#[cfg(test)]
mod tests {
    use serde_json::Map;

    use crate::chat_template::PromptTemplate;
    use crate::policy::parser::ReasoningFormat;

    fn tags(source: &str) -> Option<(String, String)> {
        PromptTemplate::as_served(source, "<s>", "</s>", Map::new())
            .thought_tags(ReasoningFormat::Think)
            .map(|tags| (tags.open, tags.close))
    }

    fn template(shown_if: &str, open: &str, close: &str, asked: &str) -> String {
        [
            "{% for m in messages %}<|im_start|>{{ m.role }}\n",
            "{% if m.role == 'assistant' and ",
            shown_if,
            " %}",
            open,
            "{{ m.reasoning_content }}",
            close,
            "{% endif %}{{ m.content or '' }}",
            "{% for c in m.tool_calls or [] %}<tool_call>\n{{ c.function | tojson }}\n",
            "</tool_call>{% endfor %}<|im_end|>\n{% endfor %}",
            "{% if add_generation_prompt %}<|im_start|>assistant\n",
            asked,
            "{% endif %}",
        ]
        .concat()
    }

    fn pair(open: &str, close: &str) -> Option<(String, String)> {
        Some((open.to_string(), close.to_string()))
    }

    /// What libllama at the pin wrote around a continued thought on these
    /// templates, for the rules the bundled templates do not all reach.
    ///
    /// Sabotage: drop the beside-a-call step, or either patch by source
    /// text, and its line goes red.
    #[test]
    fn the_tags_carry_the_whitespace_llama_cpp_learns() {
        let shown = "m.reasoning_content";
        let newlines = template(shown, "<think>\n", "\n</think>\n\n", "<think>\n");
        assert_eq!(tags(&newlines), pair("<think>\n", "\n</think>\n\n"));

        let beside_a_call = "m.reasoning_content and m.tool_calls";
        let beside_a_call = template(beside_a_call, "<think>\n", "\n</think>\n\n", "<think>\n");
        assert_eq!(tags(&beside_a_call), pair("<think>\n", "</think>\n\n"));

        let laguna = template(shown, "<think>\n", "\n</think>\n", "<think>");
        let laguna = format!("{{# laguna_glm_thinking #}}{laguna}");
        assert_eq!(tags(&laguna), pair("<think>", "</think>"));

        let nano = template(shown, "<think>", "</think>\n", "<think>\n");
        let special = "{# <SPECIAL_10> <SPECIAL_11> <SPECIAL_12> <TOOL_RESPONSE> #}";
        assert_eq!(
            tags(&format!("{special}{nano}")),
            pair("<think>\n", "</think>")
        );
    }

    /// A template that shows no thought tells its closer, with the
    /// whitespace, by what turning thinking off adds; libllama wrote these
    /// on the same template. Tags the reply parser does not read are not
    /// taken: the block is then the family's, bare.
    ///
    /// Sabotage: skip `from_the_switch`, or take any marker found.
    #[test]
    fn the_switch_tells_the_closer_and_a_foreign_marker_is_not_taken() {
        let switch =
            "{% if enable_thinking is false %}<think>\n</think>{% else %}<think>{% endif %}";
        let switch = template("false", "", "", switch);
        assert_eq!(tags(&switch), pair("<think>", "\n</think>"));

        let foreign = template("m.reasoning_content", "<b>", "</b>", "<think>\n");
        assert_eq!(tags(&foreign), pair("<think>", "</think>"));
    }

    /// A checkpoint's name can imply `<think>` where its template has no
    /// such block: none is written then.
    #[test]
    fn a_template_without_the_tag_has_no_block() {
        assert_eq!(tags(&template("false", "", "", "")), None);
    }
}
