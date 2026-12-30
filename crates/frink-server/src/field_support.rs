//! Which request fields each decode loop serves, and the refusal by name
//! of the rest.
//!
//! A request runs on one of three loops: the private one
//! (`generate::generate`), the continuous batch, or a dedicated engine
//! (`generate::generate_engine`). Which one is the server's
//! configuration and the checkpoint, neither of which the caller sees, so
//! a field one of them cannot honour is refused here rather than dropped
//! (#911). [`batch_refusal`] names every field of [`GenerationParams`]:
//! a new one does not compile until it is decided.

use crate::generate::{DecodeError, GenerationParams};
use crate::serving::batch::ContinuousBatcher;
use crate::{unsupported_feature, ApiError, Model};

/// Refuses what the loop this request will run on cannot honour.
///
/// Asked by `run_generation_emit`, which every route's decode passes
/// through, before an image is encoded; and by a stream before its 200 is
/// on the wire.
pub(crate) fn refuse_unserved(
    model: &Model,
    batcher: Option<&ContinuousBatcher>,
    params: &GenerationParams,
) -> Result<(), DecodeError> {
    let refusal = match (model, batcher) {
        (Model::Gguf(_), Some(batcher)) => {
            batcher.refuse_choices(params.choices())?;
            batch_refusal(params)
        }
        (Model::Gguf(_), None) => None,
        _ => engine_refusal(params),
    };
    match refusal {
        Some(why) => Err(DecodeError::Unsupported(why)),
        None => Ok(()),
    }
}

/// What the continuous batch cannot serve of `params`.
fn batch_refusal(params: &GenerationParams) -> Option<String> {
    let GenerationParams {
        prompt_logprobs,
        // Forked from one prefill (`serving::batch::fork`), as many as the
        // batch has seats for (`ContinuousBatcher::refuse_choices`).
        n: _,
        // Applied to the prompt before any loop sees it
        // (`Prompt::cut`).
        truncate_prompt_tokens: _,
        // Each token, through the step the private loop takes
        // (`crate::answer_tokens`): how it is drawn,
        sampling: _,
        seed: _,
        logit_bias: _,
        token_mask: _,
        grammar: _,
        grammar_type: _,
        reasoning_budget: _,
        // what ends the answer,
        stop: _,
        stop_token_ids: _,
        ignore_eos: _,
        keep_special_tokens: _,
        control_text: _,
        // and what is reported of it.
        reports: _,
        serving: _,
        live: _,
        // The scheduler's own: admission, preemption, aborts, the prefix
        // tree.
        max_tokens: _,
        priority: _,
        cancel: _,
        cache_salt: _,
        // Around the batch, in `run_generation_emit`: the adapter lease,
        // and the count of reasoning tokens.
        lora: _,
        reasoning: _,
        // The batch steps every choice together whatever it says.
        interleave_choices: _,
    } = params;
    if prompt_logprobs.is_some() {
        return Some(prompt_scores("under continuous batching"));
    }
    None
}

/// What a dedicated engine cannot serve of `params`.
fn engine_refusal(params: &GenerationParams) -> Option<String> {
    if params.n > 1 {
        // A KDA / MLA recurrent state is a reduction over the whole
        // prefix, so there is no cache to clone into a second choice.
        return Some(
            "`n` > 1 and `best_of` > 1 need a forkable KV cache, and this checkpoint runs on an \
             engine whose state collapses history irreversibly. Send the request n times"
                .to_string(),
        );
    }
    params
        .prompt_logprobs
        .map(|_| prompt_scores("on this checkpoint's engine"))
}

fn prompt_scores(whose: &str) -> String {
    format!(
        "`prompt_logprobs`, and `echo` with `logprobs`, need logits for every position of the \
         prompt, which is not implemented {whose}"
    )
}

/// Refuses what a chat STREAM has no way to say, whichever loop runs it.
pub(crate) fn refuse_on_chat_stream(
    wants_logprobs: bool,
    ranks_candidates: bool,
) -> Result<(), ApiError> {
    if wants_logprobs {
        return Err(unsupported_feature(
            "`logprobs` is not implemented with `stream` on /v1/chat/completions, whose chunks \
             do not carry it; send the request without `stream`",
        ));
    }
    if ranks_candidates {
        return Err(unsupported_feature(
            "`best_of` greater than `n` cannot be streamed: which answers are the best is known \
             only once every one has ended; send the request without `stream`",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
