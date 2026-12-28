//! Replies with a thought, from templates whose generation prompt does not
//! open one, served under a name that says nothing: the template alone
//! says that the model thinks. Held to the pin's reading.

use super::*;

/// Sabotage: ask `ReasoningFormat::infer` alone in
/// `PromptTemplate::reasoning_format`, or leave `ThoughtTags::used` out of
/// what the template implies; the thought stays in `content`. MiniMax-M3's
/// cases hold its calls too: return `None` from `m3_read`.
#[test]
fn a_thought_is_read_under_a_name_that_says_nothing() {
    let think = include_str!("../../tests/llama_replies/think_cases.json");
    check_replies(
        include_str!("../../tests/llama_renders/Qwen-Qwen3-0.6B.jinja"),
        "<|im_start|>assistant\n",
        think,
        include_str!("../../tests/llama_replies/Qwen-Qwen3-0.6B.json"),
        &[],
    );
    check_replies(
        include_str!("../../tests/llama_renders/GLM-4.6.jinja"),
        "<|assistant|>",
        think,
        include_str!("../../tests/llama_replies/GLM-4.6.json"),
        &[],
    );
    check_replies(
        include_str!("../../tests/llama_renders/MiniMax-M3.jinja"),
        "]~b]ai\n",
        include_str!("../../tests/llama_replies/minimax_m3_cases.json"),
        include_str!("../../tests/llama_replies/MiniMax-M3.json"),
        // Its parser fails what its grammar would not have let through.
        &[(
            "text after a call",
            Reply {
                content: "Done.".to_string(),
                calls: vec![Call {
                    name: "write_file".to_string(),
                    arguments: r#"{"path":"a"}"#.to_string(),
                    ..Call::default()
                }],
                ..Reply::default()
            },
        )],
    );
}

/// The token count and the budget ask the same question, so they see the
/// thought too. A name of another family changes nothing.
#[test]
fn the_count_and_the_budget_see_the_family_the_template_shows() {
    use crate::policy::parser::{PromptBlock, ReasoningFormat};
    use crate::reasoning_budget::ReasoningBudget;
    for (source, family, reply) in [
        (
            include_str!("../../tests/llama_renders/Qwen-Qwen3-0.6B.jinja"),
            ReasoningFormat::Think,
            "<think>Hm</think>4",
        ),
        (
            include_str!("../../tests/llama_renders/GLM-4.6.jinja"),
            ReasoningFormat::Think,
            "<think>Hm</think>4",
        ),
        (
            include_str!("../../tests/llama_renders/MiniMax-M3.jinja"),
            ReasoningFormat::MiniMaxM3,
            "<mm:think>Hm</mm:think>4",
        ),
    ] {
        let template = PromptTemplate::as_served(source, "<s>", "</s>", Map::new());
        for name in ["served", "gpt-oss-20b", "llama"] {
            assert_eq!(template.reasoning_format(name), Some(family), "{name}");
        }
        assert!(ReasoningBudget::unsupported_for(Some(family)).is_none());
        let ids: Vec<usize> = (0..reply.len()).collect();
        let counted =
            crate::reasoning_tokens::count(Some(family), PromptBlock::Absent, &ids, |id| {
                reply[id[0]..id[0] + 1].to_string()
            });
        assert_eq!(counted, Some(reply.len() - 1));
    }
}

/// Qwen3-Coder never thinks, and its template has no tag: a reply that
/// begins with one is text, whatever the name. A template that only
/// mentions the tag implies nothing.
///
/// Sabotage: leave `never_thinks` out; "Qwen3-Coder" reads a thought.
#[test]
fn a_model_that_never_thinks_gets_no_thought_parser() {
    let coder = include_str!("../../tests/llama_grammars/Qwen3-Coder.jinja");
    let coder = PromptTemplate::as_served(coder, "<s>", "</s>", Map::new());
    for name in ["served", "Qwen3-Coder-30B"] {
        assert_eq!(coder.reasoning_format(name), None, "{name}");
    }
    let mention = "{# no <think> here #}{% for m in messages %}{{ m.content }}{% endfor %}";
    let mention = PromptTemplate::as_served(mention, "<s>", "</s>", Map::new());
    assert_eq!(mention.reasoning_format("served"), None);
}

/// What else in a template says that the model thinks: a generation prompt
/// that always opens the block, a history that cuts old thoughts off
/// (upstream's patch for old Qwen and DeepSeek templates), and DeepSeek's
/// own call markup, whose opener ends a thought too.
///
/// Sabotage: leave out `probe_opens_think`, the `cut` rule of
/// `ThoughtTags::of`, its closer, or the DSML arm; each has its line here.
#[test]
fn the_template_says_which_family_thinks() {
    use crate::policy::parser::ReasoningFormat;
    let family = |source: &str| {
        PromptTemplate::as_served(source, "<s>", "</s>", Map::new()).reasoning_format("served")
    };
    let turns = "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}";
    let opens =
        format!("{turns}{{% if add_generation_prompt %}}<|assistant|><think>\n{{% endif %}}");
    assert_eq!(family(&opens), Some(ReasoningFormat::Think));

    let cuts = "{# the model writes <think> itself #}{% for m in messages %}<|{{ m.role }}|>\
                {{ m.content.split('</think>')[-1] }}{% endfor %}\
                {% if add_generation_prompt %}<|assistant|>{% endif %}";
    assert_eq!(family(cuts), Some(ReasoningFormat::Think));

    // A replayed thought with its closer only.
    let closes = "{# <think> is the model's #}{% for m in messages %}<|{{ m.role }}|>\
                  {% if m.reasoning_content %}{{ m.reasoning_content }}</think>{% endif %}\
                  {{ m.content }}{% endfor %}";
    assert_eq!(family(closes), Some(ReasoningFormat::Think));

    // Muse Glimmer, and not Muse Spark, whose template upstream knows by
    // `to=commentary`.
    let glimmer = format!("{{# <atem:function_calls> <|eom|> #}}{turns}");
    assert_eq!(family(&glimmer), Some(ReasoningFormat::MuseGlimmer));
    let spark = format!("{{# to=commentary #}}{glimmer}");
    assert_eq!(family(&spark), None);

    for deepseek in [
        include_str!("../../tests/llama_renders/deepseek-ai-DeepSeek-V3.2.jinja"),
        include_str!("../../tests/llama_renders/deepseek-ai-DeepSeek-V4.jinja"),
    ] {
        assert_eq!(family(deepseek), Some(ReasoningFormat::DeepSeekV32));
    }
}

/// MiniMax-M1's template says nothing about thoughts and its prompt opens
/// none, so the name decides, and the model's own opener begins the block.
/// The reply has the shape that `function_call_guide.md` in the model's
/// repository shows.
///
/// Sabotage: leave "minimax" out of `ReasoningFormat::infer`.
#[test]
fn minimax_m1_opens_its_thought_itself() {
    let source = "{% for m in messages %}<beginning_of_sentence>{{ m.role }}\n\
                  {{ m.content }}<end_of_sentence>\n{% endfor %}\
                  {% if add_generation_prompt %}<beginning_of_sentence>ai name=assistant\n{% endif %}";
    let template = PromptTemplate::as_served(source, "<s>", "</s>", Map::new());
    let posture = OutputPosture::resolve_full(
        template.reasoning_format("MiniMax-M1-80k"),
        template.tool_call_format("MiniMax-M1-80k"),
        "<beginning_of_sentence>ai name=assistant\n",
    );
    let text = "<think>\nTwo and two.\n</think>\n\nFour.";
    let whole = parse_output(text, &[], posture.clone());
    assert_eq!(whole.content, "Four.");
    assert_eq!(
        whole.reasoning.as_deref().map(str::trim),
        Some("Two and two.")
    );
    let each = text.split_inclusive(|_: char| true);
    let sent = streamed(&(posture, Vec::new()), each);
    assert_eq!(sent.content, "Four.");
    assert_eq!(sent.reasoning.trim(), "Two and two.");
}

/// Apriel 1.6's prompt opens the thought with a sentence, which llama.cpp
/// puts in front of the thought it returns. Here a reply is what the model
/// wrote.
///
/// Sabotage: in `reasoning::is_apriel_template`, say `false`; red. In
/// `PromptTemplate::thought_tags`, return Apriel's; the grammar comparison
/// is red.
#[test]
fn an_apriel_thought_ends_at_the_final_response() {
    let sentence = "\"reasoning\": \"Here are my reasoning steps:\\n";
    let golden = include_str!("../../tests/llama_replies/Apriel-1.6-15b-Thinker-fixed.json");
    assert!(golden.contains(sentence));
    check_replies(
        include_str!("../../tests/llama_grammars/Apriel-1.6-15b-Thinker-fixed.jinja"),
        "\n<|begin_assistant|>\nHere are my reasoning steps:\n",
        include_str!("../../tests/llama_replies/apriel_1_6_cases.json"),
        &golden.replace(sentence, "\"reasoning\": \""),
        // llama.cpp has the turn's own `<|begin_assistant|>` in it.
        &[(
            "left in the text",
            Reply {
                content: "Here are my reasoning steps:\nHm.\n[BEGIN FINAL RESPONSE]\nFour."
                    .to_string(),
                ..Reply::default()
            },
        )],
    );
}
