use super::*;
use frink_models::config::test_dense_fixture;
use frink_models::KvShape;

mod admission;
mod choices_and_drafts;
#[cfg(feature = "metal")]
mod metal_turns;
mod ngram;
mod paged;
mod prefix_reuse;
mod stopping;
mod window;

pub(super) fn small_decoder() -> Decoder {
    Decoder::new_random_small(test_dense_fixture(), 2, 256)
}

/// A fixture of `frink-models` by its name, over an F32 cache.
fn fixture_decoder(name: &str) -> Decoder {
    let path = format!(
        "{}/../frink-models/tests/fixtures/{name}_tiny.gguf",
        env!("CARGO_MANIFEST_DIR")
    );
    let file = frink_gguf::GgufFile::open(&path).expect("fixture opens");
    let mut cfg = frink_models::ModelConfig::from_gguf(&file).expect("fixture config");
    cfg.kv_types = frink_core::kv_store::KvDtype::F32.into();
    Decoder::from_gguf(&path, cfg).expect("fixture loads")
}

/// `p` under a grammar that binds from the first token.
fn with_test_grammar(mut p: GenerationParams, src: &str) -> GenerationParams {
    p.grammar = Some(std::sync::Arc::new(
        frink_models::grammar::Grammar::from_str_with_root(src, "root").expect("parses"),
    ));
    p
}

pub(super) fn greedy_params(max_tokens: usize) -> GenerationParams {
    GenerationParams {
        priority: None,
        cache_salt: None,
        prompt_logprobs: None,
        reports: crate::token_probs::Reports::Nothing,
        reasoning: None,
        max_tokens,
        sampling: SamplingParams::default(),
        seed: 1,
        n: 1,
        interleave_choices: false,
        logit_bias: crate::logit_bias::LogitBias::default(),
        keep_special_tokens: false,
        control_text: Default::default(),
        truncate_prompt_tokens: None,
        token_mask: crate::token_mask::TokenMask::default(),
        stop: Vec::new(),
        stop_token_ids: Vec::new(),
        grammar: None,
        grammar_type: crate::grammar_request::GrammarType::User,
        cancel: None,
        serving: None,
        live: None,
        ignore_eos: false,
        reasoning_budget: crate::reasoning_budget::ReasoningBudget::Unrestricted,
        lora: None,
    }
}

/// Discovers the real greedy-argmax next-token id after `prompt_ids`
/// via `forward_batch` (ground truth: its last returned row predicts
/// the token immediately after the full prompt, exactly what
/// `generate` computes as its first generation-loop `logits` value)
/// -- not by decoding it to text and reading bytes back, which is
/// lossy for `ByteTokenizer`: a standalone byte >= 128 is not valid
/// UTF-8 on its own, so `String::from_utf8_lossy` replaces it with
/// the 3-byte U+FFFD replacement character, and reading
/// `s.bytes().next()` off that recovers 0xEF (239), not the
/// original token id.
fn greedy_next_token_after(decoder: &Decoder, prompt_ids: &[usize]) -> usize {
    let mut caches: Vec<KvCache> = decoder.config.new_kv_caches();
    let logits = decoder
        .forward_batch(prompt_ids, 0, &mut caches)
        .pop()
        .unwrap();
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap()
}

/// A decode loop whose next token is scripted, so the two stop
/// layers can be exercised on exactly the token sequence they are
/// meant to react to rather than on whatever a random decoder
/// happens to emit.
///
/// `script` is the token id produced at each step; `render` is how
/// each id detokenizes.
fn run_scripted(
    script: &[usize],
    render: impl Fn(usize) -> String,
    params: &GenerationParams,
) -> (FinishReason, Vec<usize>, Vec<String>) {
    run_scripted_with_stops(script, render, params, StopTokens::from_eos(None))
}

fn run_scripted_with_stops(
    script: &[usize],
    render: impl Fn(usize) -> String,
    params: &GenerationParams,
    stop_tokens: StopTokens,
) -> (FinishReason, Vec<usize>, Vec<String>) {
    try_run_scripted_with_stops(script, render, params, stop_tokens)
        .expect("an unconstrained script cannot fail to decode")
}

/// As [`run_scripted_with_stops`], for the tests that are ABOUT a
/// generation that stops with an error -- a grammar with no legal
/// continuation. Everything else goes through the unwrapping
/// version, so a decode that starts failing is a test failure
/// rather than a quietly different return value.
fn try_run_scripted_with_stops(
    script: &[usize],
    render: impl Fn(usize) -> String,
    params: &GenerationParams,
    stop_tokens: StopTokens,
) -> Result<(FinishReason, Vec<usize>, Vec<String>), DecodeError> {
    let vocab = script.iter().copied().max().unwrap_or(0) + 2;
    let logits_for = |id: usize| {
        let mut v = vec![0.0f32; vocab];
        v[id] = 10.0;
        v
    };
    let mut next = 0usize;
    let mut take = || {
        let id = script
            .get(next)
            .copied()
            .unwrap_or(script[script.len() - 1]);
        next += 1;
        id
    };
    let first = logits_for(take());
    let mut chunks: Vec<String> = Vec::new();
    let (finish, ids, _, _probs) = crate::sampling_loop::sample_until_stop(
        first,
        0,
        // A scripted-logits harness with no real prompt: the empty
        // half is the truth here, not an omission.
        &[],
        &stop_tokens,
        params,
        |ids| {
            ids.iter()
                .copied()
                .map(&render)
                .collect::<String>()
                .into_bytes()
        },
        &mut |_tok: usize, _pos: usize| logits_for(take()),
        |chunk| chunks.push(chunk.to_string()),
        &render,
        0,
    )?;
    Ok((finish, ids, chunks))
}

fn scripted_params(max_tokens: usize) -> GenerationParams {
    GenerationParams {
        priority: None,
        cache_salt: None,
        prompt_logprobs: None,
        reports: crate::token_probs::Reports::Nothing,
        reasoning: None,
        max_tokens,
        sampling: SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        },
        seed: 1,
        n: 1,
        interleave_choices: false,
        logit_bias: crate::logit_bias::LogitBias::default(),
        keep_special_tokens: false,
        control_text: Default::default(),
        truncate_prompt_tokens: None,
        token_mask: crate::token_mask::TokenMask::default(),
        stop: Vec::new(),
        stop_token_ids: Vec::new(),
        grammar: None,
        grammar_type: crate::grammar_request::GrammarType::User,
        cancel: None,
        serving: None,
        live: None,
        ignore_eos: false,
        reasoning_budget: crate::reasoning_budget::ReasoningBudget::Unrestricted,
        lora: None,
    }
}

pub(super) fn pool_config(pool: Arc<Mutex<KvBlockPool>>, queue_wait: Duration) -> KvPoolConfig {
    KvPoolConfig {
        pool,
        queue_wait,
        byte_budget: None,
    }
}

fn paged_config(decoder: &Decoder, block_size: usize, blocks: usize) -> PagedKvConfig {
    paged_config_with_radix(decoder, block_size, blocks, false)
}

pub(super) fn paged_config_with_radix(
    decoder: &Decoder,
    block_size: usize,
    blocks: usize,
    share_prefixes: bool,
) -> PagedKvConfig {
    PagedKvConfig {
        store: Arc::new(decoder.config.new_paged_kv(block_size, blocks)),
        queue_wait: Duration::ZERO,
        radix: share_prefixes.then(|| {
            Arc::new(Mutex::new(crate::policy::radix::SaltedRadix::new(
                block_size,
            )))
        }),
        anchor_token: None,
        slide_interval: crate::policy::pool_budget::DEFAULT_SWA_EVICTION_INTERVAL,
    }
}

/// A model where EVERY layer slides by the same window, which is
/// what makes a page group releasable: the group holds one block in
/// every layer, so one full-attention layer would still be reading
/// the block the slide gave away.
fn windowed_decoder(window: usize) -> Decoder {
    let mut cfg = test_dense_fixture();
    cfg.sliding_window = Some(window);
    cfg.swa_layers = frink_models::swa_layers::SwaLayers::All;
    Decoder::new_random_small(cfg, 2, 256)
}

fn run_to_completion(max_tokens: usize) -> GenerationParams {
    GenerationParams {
        // Every one of these tokens must actually be generated, or
        // a run that stopped at token 5 would "pass" a test about
        // what happens after 200.
        ignore_eos: true,
        ..greedy_params(max_tokens)
    }
}
