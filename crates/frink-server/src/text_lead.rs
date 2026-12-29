//! What stands before the text of a continued message that has no thought.
//!
//! A template's generation prompt can leave the model inside a thought, or
//! in front of a header it would write itself. Text put there is read as
//! something else, so llama.cpp closes an empty thought first, or writes
//! the header. Its hand-written readers each have their own words for it
//! (`common/parsers/*.cpp`, under `has_continuation`), picked by the
//! template's text (`common_chat_template_detect_params_init`); those are
//! here. Every other template's come from its own tags
//! ([`crate::thought_tags`]). The render census holds both to libllama's.

use crate::policy::parser::muse;

/// The generation prompt to write in place of the template's `own`, up to
/// the text, or `None` if llama.cpp has no reader of its own for `source`.
pub(crate) fn of_reader(source: &str, own: &str) -> Option<String> {
    let has = |needle: &str| source.contains(needle);
    let lead = if has("chat_format=llm-jp-harmony-v1") {
        "<|start|>assistant<|channel|>analysis<|message|><|end|>\
         <|start|>assistant<|channel|>final<|message|>"
    } else if muse::is_muse_template(source) {
        return Some(format!("{}{}", muse::THOUGHT_OPEN, muse::THOUGHT_TO_ANSWER));
    } else if has("<|channel_start|>") && has("<toolcalls>") {
        "<|im_start|>assistant<|channel_start|>analysis<|content|><|channel_end|>\
         <|channel_start|>final<|content|>"
    } else if has(">>>all") && has(">>>${recipient}") {
        "<|start_header_id|>assistant<|end_header_id|>\n\n>>>all\n"
    } else if has("<|tool_calls_section_begin|>") && has("<|tool_call_begin|>") {
        "<|im_assistant|>assistant<|im_middle|><think></think>"
    } else if has("<|open|>") && has("<|close|>") && has("<|end_of_msg|>") {
        "<|open|>message role=\"assistant\"<|sep|><|open|>think<|sep|>\
         <|close|>think<|sep|><|open|>response<|sep|>"
    } else if has("<|ifm|im_start|>") && has("<ifm|tool_calls>") {
        return k2_horizon(own);
    } else if has("<|START_TEXT|>") && has("<|START_ACTION|>") {
        "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|><|START_THINKING|><|END_THINKING|><|START_TEXT|>"
    } else if (has("<|tool_list_start|>") && has("<|tool_list_end|>")) || has("List of tools: ") {
        "<|im_start|>assistant\n<think></think>"
    } else if has("You are Apertus 1.5 Omni") && has("<|inner_prefix|>") {
        "<|assistant_start|>"
    } else if is_deepseek_v4(source) {
        "<｜Assistant｜></think>"
    } else {
        return None;
    };
    Some(lead.to_string())
}

/// K2 Horizon's tag names the effort, which its generation prompt shows.
fn k2_horizon(own: &str) -> Option<String> {
    let tag = &own[own.find("<ifm|think")? + 1..];
    let tag = &tag[..tag.find('>')?];
    Some(format!("<|ifm|im_start|>assistant\n<{tag}>\n</{tag}>"))
}

/// DeepSeek V4's calls are V3.2's under another name
/// (`common/parsers/deepseek.cpp`, `is_v4`).
fn is_deepseek_v4(source: &str) -> bool {
    let has = |needle: &str| source.contains(needle);
    !has("function_calls")
        && ((has("dsml_token") && has("DSML") && has("tool_calls")) || has("｜DSML｜ calls>"))
}
