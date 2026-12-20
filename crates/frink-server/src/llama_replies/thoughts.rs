//! Replies with a thought, from templates whose generation prompt does not
//! open one, served under a name that says nothing: the template alone
//! says that the model thinks. Held to the pin's reading.

use super::*;

/// Sabotage: ask `ReasoningFormat::infer` alone in
/// `PromptTemplate::reasoning_format`, or leave `ThoughtTags::used` out of
/// what the template implies; the thought stays in `content`.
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
        &[],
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

    for deepseek in [
        include_str!("../../tests/llama_renders/deepseek-ai-DeepSeek-V3.2.jinja"),
        include_str!("../../tests/llama_renders/deepseek-ai-DeepSeek-V4.jinja"),
    ] {
        assert_eq!(family(deepseek), Some(ReasoningFormat::DeepSeekV32));
    }
}
