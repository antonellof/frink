//! Every way a generation ends: length, EOS, stops, grammar, cancel.

use super::*;

/// Regression test for a real bug caught by close reading, not by
/// any earlier test (the earlier tests only checked `generate`
/// against a test helper that replicated the same buggy pattern,
/// so they never could have caught it): `generate`'s original
/// prompt-processing loop pushed every prompt token into the KV
/// cache once (correct), then its first generation-loop iteration
/// re-processed the *last* prompt token a second time via another
/// `forward_token` call at the wrong position (`tokens.len()`
/// instead of its real position `tokens.len() - 1`) just to obtain
/// logits -- silently duplicating that token in the cache with a
/// different RoPE rotation applied, corrupting every subsequent
/// position's attention. Fixed by capturing the prompt loop's own
/// last-iteration logits instead of discarding and re-deriving
/// them. This locks in the fixed pattern (which `generate` uses
/// internally) against `forward_batch`'s independent ground truth.
#[test]
fn prompt_processing_matches_forward_batch_ground_truth_with_no_duplicate_position() {
    // About a KV cache in host memory; Metal attention keeps it on the device.
    let _host = frink_core::weight_matrix::HostScope::new();
    let decoder = small_decoder();
    let tokens = vec![1usize, 2, 3, 4];

    let mut fresh_caches: Vec<KvCache> = decoder.config.new_kv_caches();
    let batch_logits = decoder.forward_batch(&tokens, 0, &mut fresh_caches);
    let ground_truth_next_logits = batch_logits.last().unwrap().clone();

    // The exact pattern `generate` now uses: one forward_token call
    // per prompt token, keeping the last call's logits.
    let mut caches: Vec<KvCache> = decoder.config.new_kv_caches();
    let mut logits = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        logits = decoder.forward_token(tok, pos, &mut caches);
    }

    assert_eq!(
        caches[0].positions(),
        fresh_caches[0].positions(),
        "must not push any position beyond the real prompt length"
    );
    // Tolerance, not bit equality. `forward_token` goes through
    // `WeightMatrix::apply` (one activation) and `forward_batch`
    // through `apply_batch`, and since the CPU batch GEMM kernels
    // landed those are different kernels with different f32
    // accumulation orders -- on aarch64 the batched path uses the
    // i8mm interleave-8 GEMM. So they agree to last-ulp, not
    // bit-for-bit. llama.cpp has the same batch-vs-sequential
    // property. The engine-side twin of this test was relaxed for
    // the same reason; this one only shows up on a host where the
    // aarch64 kernels actually run.
    assert_eq!(logits.len(), ground_truth_next_logits.len());
    for (i, (a, b)) in logits.iter().zip(&ground_truth_next_logits).enumerate() {
        assert!(
            (a - b).abs() <= 1e-5 * a.abs().max(1.0),
            "logit {i} predicting the first generated token: sequential {a} vs forward_batch {b}"
        );
    }
}

/// End-to-end version of the same property: `generate`'s full
/// greedy decode loop (prompt processing + iterative generation)
/// must produce exactly the token sequence an independent
/// step-by-step computation (via `forward_batch` for the prompt,
/// then `forward_token` once per new position, argmax at each
/// step) would produce. Restricted to ASCII byte values so
/// `ServerTokenizer::Byte`'s `decode` is lossless in both
/// directions and the generated text can be compared back to
/// token ids exactly.
#[test]
fn generate_greedy_output_matches_independent_step_by_step_computation() {
    let decoder = small_decoder();
    let prompt_ids = vec![1usize, 2, 3];
    let prompt = String::from_utf8(prompt_ids.iter().map(|&b| b as u8).collect()).unwrap();
    let max_tokens = 8;

    // Independent computation: forward_batch over the prompt, then
    // one forward_token + argmax per new position, decoding each
    // generated id one at a time and concatenating -- exactly
    // `generate`'s own decode granularity (`ServerTokenizer::Byte`
    // is lossy per non-ASCII byte, so decoding token-by-token vs.
    // decoding the whole sequence at once are not equivalent; this
    // must replicate the real call pattern, not just the ids).
    let mut caches: Vec<KvCache> = decoder.config.new_kv_caches();
    let mut logits = decoder
        .forward_batch(&prompt_ids, 0, &mut caches)
        .pop()
        .unwrap();
    let mut expected_text = String::new();
    for pos in (prompt_ids.len()..).take(max_tokens) {
        let next = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        expected_text.push_str(&ServerTokenizer::Byte.decode(&[next]));
        logits = decoder.forward_token(next, pos, &mut caches);
    }

    let mut actual_text = String::new();
    generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &greedy_params(max_tokens),
        None,
        None,
        None,
        None,
        None,
        |_, s| actual_text.push_str(s),
    )
    .unwrap();

    assert_eq!(actual_text, expected_text);
}

#[test]
fn rejects_out_of_vocab_prompt_tokens() {
    // ByteTokenizer emits raw bytes; vocab 32 makes ASCII letters OOV.
    let decoder = Decoder::new_random_small(test_dense_fixture(), 2, 32);
    let result = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        "hello",
        &greedy_params(4),
        None,
        None,
        None,
        None,
        None,
        |_, _| {},
    );
    assert!(matches!(result, Err(DecodeError::TokenOutOfVocab { .. })));
}

#[test]
fn greedy_generation_hits_length_without_eos() {
    let decoder = small_decoder();
    let prompt = String::from_utf8(vec![1u8, 2, 3]).unwrap();
    let mut chunks = String::new();
    let (finish, _rows, _ids, _usage) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &greedy_params(5),
        None,
        None,
        None,
        None,
        None,
        |_, s| chunks.push_str(s),
    )
    .unwrap();
    assert_eq!(finish[0].0, FinishReason::Length);
}

/// A cancel raised while the loop is running must actually stop it,
/// keep whatever was already decoded, and say `Cancelled` -- not
/// `Stop`, which a client would render as a finished answer.
#[test]
fn a_cancelled_generation_stops_early_and_keeps_its_tokens() {
    let decoder = small_decoder();
    let prompt = String::from_utf8(vec![1u8, 2, 3]).unwrap();
    let cancel = crate::cancel::CancelToken::new();

    let mut params = greedy_params(200);
    params.cancel = Some(cancel.clone());

    let mut chunks = String::new();
    let mut emitted = 0usize;
    let (finish, _rows, _ids, usage) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &params,
        None,
        None,
        None,
        None,
        None,
        |_, s| {
            chunks.push_str(s);
            emitted += 1;
            // Stands in for the socket dropping (or `/v1/cancel`
            // arriving) a few tokens into the answer.
            if emitted == 3 {
                cancel.cancel();
            }
        },
    )
    .unwrap();

    assert_eq!(finish[0].0, FinishReason::Cancelled);
    assert!(
        usage.completion_tokens < 200,
        "cancelling did not shorten the decode: {} tokens",
        usage.completion_tokens
    );
    assert!(
        !chunks.is_empty(),
        "the tokens decoded before the cancel must survive it"
    );
}

/// A generation nobody cancelled must be untouched by the machinery
/// -- the flag is polled every token, so a bug here would shorten
/// every answer on the server.
#[test]
fn an_uncancelled_generation_runs_to_its_normal_end() {
    let decoder = small_decoder();
    let prompt = String::from_utf8(vec![1u8, 2, 3]).unwrap();
    let mut params = greedy_params(5);
    params.cancel = Some(crate::cancel::CancelToken::new());

    let (finish, _rows, _ids, usage) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &params,
        None,
        None,
        None,
        None,
        None,
        |_, _| {},
    )
    .unwrap();
    assert_eq!(finish[0].0, FinishReason::Length);
    assert_eq!(usage.completion_tokens, 5);
}

#[test]
fn eos_token_stops_generation_before_max_tokens() {
    let decoder = small_decoder();
    let prompt_ids = vec![1usize, 2];
    let prompt = String::from_utf8(prompt_ids.iter().map(|&b| b as u8).collect()).unwrap();

    // ByteTokenizer::encode is a lossless direct byte->id mapping
    // (only decode is lossy, see greedy_next_token_after's doc
    // comment), so `generate`'s internal prompt replay reaches
    // exactly the same state as this direct computation.
    let eos = greedy_next_token_after(&decoder, &prompt_ids);

    let (finish, _rows, _ids, _usage) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::from_eos(Some(eos)),
        None,
        &prompt,
        &greedy_params(50),
        None,
        None,
        None,
        None,
        None,
        |_, _| {},
    )
    .unwrap();
    assert_eq!(
            finish[0].0,
            FinishReason::Stop,
            "generation must stop as soon as the greedy-chosen token matches eos_id, not run to max_tokens"
        );
}

/// The bug this replaced: every server decode loop carried a single
/// `eos_id`, so a Llama-3 checkpoint (whose `eos_token_id` is
/// `<|end_of_text|>` while turns end with `<|eot_id|>`) or a gemma-2
/// one (`<end_of_turn>`) ran past the end of its own turn to
/// `max_tokens` over HTTP even after `eog_token_ids` landed for the
/// CLI. Here the metadata EOS is deliberately a token the model will
/// never pick, and the *turn ender* is the greedy next token: only a
/// loop that consults the whole set stops.
#[test]
fn a_turn_ender_that_is_not_the_metadata_eos_still_stops_generation() {
    let decoder = small_decoder();
    let prompt_ids = vec![1usize, 2];
    let prompt = String::from_utf8(prompt_ids.iter().map(|&b| b as u8).collect()).unwrap();
    let turn_ender = greedy_next_token_after(&decoder, &prompt_ids);
    let never_sampled = (turn_ender + 1) % decoder.config.vocab_size;

    let stop = StopTokens::from_eos(Some(never_sampled)).with_id(Some(turn_ender));
    let (finish, _rows, _ids, usage) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &stop,
        None,
        &prompt,
        &greedy_params(50),
        None,
        None,
        None,
        None,
        None,
        |_, _| {},
    )
    .unwrap();
    assert_eq!(finish[0].0, FinishReason::Stop);
    assert_eq!(
        usage.completion_tokens, 0,
        "the very first sampled token was the turn ender"
    );
}

#[test]
fn a_stop_sequence_that_never_matches_does_not_drop_any_generated_content() {
    // The hold-back buffering (needed so a stop sequence spanning
    // more than one token is never partially flushed) must not
    // silently swallow output when no stop sequence ever matches:
    // the final emitted text must be byte-for-byte identical to an
    // otherwise-identical run with no stop sequences configured at
    // all, since the buffering is purely about *when* text is
    // flushed, never *whether* it is.
    let decoder = small_decoder();
    let prompt = String::from_utf8(vec![1u8]).unwrap();

    let mut baseline = String::new();
    let (baseline_finish, _rows, _ids, _usage) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &greedy_params(20),
        None,
        None,
        None,
        None,
        None,
        |_, s| baseline.push_str(s),
    )
    .unwrap();

    let mut with_unmatchable_stop = String::new();
    let (stop_finish, _rows, _ids, _usage2) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &GenerationParams {
            priority: None,
            cache_salt: None,
            prompt_logprobs: None,
            reports: crate::token_probs::Reports::Nothing,
            reasoning: None,
            max_tokens: 20,
            sampling: SamplingParams::default(),
            seed: 1,
            n: 1,
            interleave_choices: false,
            logit_bias: crate::logit_bias::LogitBias::default(),
            keep_special_tokens: false,
            control_text: Default::default(),
            truncate_prompt_tokens: None,
            token_mask: crate::token_mask::TokenMask::default(),
            stop: vec!["ZZ_NEVER_MATCHES_ZZ".to_string()],
            stop_token_ids: Vec::new(),
            grammar: None,
            grammar_type: crate::grammar_request::GrammarType::User,
            cancel: None,
            serving: None,
            live: None,
            ignore_eos: false,
            reasoning_budget: crate::reasoning_budget::ReasoningBudget::Unrestricted,
            lora: None,
        },
        None,
        None,
        None,
        None,
        None,
        |_, s| with_unmatchable_stop.push_str(s),
    )
    .unwrap();

    assert_eq!(baseline_finish[0].0, FinishReason::Length);
    assert_eq!(stop_finish[0].0, FinishReason::Length);
    assert_eq!(with_unmatchable_stop, baseline);
}

/// The wiring #124 was about, end to end through the decode loop.
///
/// The unit tests in `crate::utf8_stream` prove the buffer works.
/// They cannot prove `sample_until_stop` USES it, and that call is
/// the whole fix -- the same gap that let a batched row ship with
/// no timings. So this drives the real loop with a tokenizer whose
/// tokens are single bytes, which is exactly what a byte-fallback
/// vocabulary does to an emoji.
///
/// It cannot go through `run_scripted`: that helper's `render`
/// returns `String`, and half a character has no `String`.
#[test]
fn a_character_split_across_tokens_is_emitted_whole_by_the_decode_loop() {
    let smiley = "😊".as_bytes().to_vec();
    assert_eq!(smiley.len(), 4, "the point of this test");
    let vocab = smiley.len() + 2;
    let logits_for = |id: usize| {
        let mut v = vec![0.0f32; vocab];
        v[id] = 10.0;
        v
    };
    let len = smiley.len();
    let mut next = 0usize;
    let mut take = move || {
        let id = next.min(len - 1);
        next += 1;
        id
    };
    let first = logits_for(take());
    let bytes = smiley;
    let mut chunks: Vec<String> = Vec::new();
    let (_finish, ids, _, _probs) = crate::sampling_loop::sample_until_stop(
        first,
        0,
        &[],
        &StopTokens::default(),
        &scripted_params(4),
        // One byte per token: each of the middle ones is invalid
        // UTF-8 on its own, which is the whole problem.
        |ids| ids.iter().map(|&id| bytes[id]).collect(),
        &mut |_tok: usize, _pos: usize| logits_for(take()),
        |chunk| chunks.push(chunk.to_string()),
        &|_id| String::new(),
        0,
    )
    .expect("decode");

    assert_eq!(ids.len(), 4, "four tokens, one per byte");
    assert_eq!(
        chunks.concat(),
        "😊",
        "a character split across tokens must not be decoded per token"
    );
    assert!(
        !chunks.concat().contains(char::REPLACEMENT_CHARACTER),
        "the bytes were valid UTF-8 together; only the split made them look invalid"
    );
}

/// A grammar reaches the PRIVATE decode loop -- the one `generate`
/// runs -- and both of its halves do.
///
/// The script wants token 2 ("c") at every step, and `root ::= "ab"`
/// makes that illegal at every step. The mask alone would give
/// `[0, 0]`, because without the accept the grammar keeps answering
/// "what may the FIRST token be?"; both halves give `[0, 1]`, which
/// is the only string this grammar admits.
///
/// The vacuity check is the unconstrained run below it: the same
/// script with no grammar must produce the token the grammar had to
/// take away, or this proves nothing.
#[test]
fn a_grammar_constrains_the_private_decode_loop() {
    let render = |id: usize| char::from(b'a' + id as u8).to_string();
    let script = [2usize, 2, 2, 2];

    let unconstrained = run_scripted(&script, render, &scripted_params(2));
    assert_eq!(
        unconstrained.1,
        vec![2, 2],
        "the model wants \"cc\", so a grammar forbidding it has work to do"
    );

    let mut params = scripted_params(2);
    params.grammar = Some(std::sync::Arc::new(
        frink_models::grammar::Grammar::from_str_with_root(r#"root ::= "ab""#, "root")
            .expect("test grammar parses"),
    ));
    let (finish, ids, chunks) = run_scripted(&script, render, &params);
    assert_eq!(
        ids,
        vec![0, 1],
        "the grammar was not applied token by token"
    );
    assert_eq!(chunks.concat(), "ab");
    assert_eq!(finish, FinishReason::Length);
}

/// The same loop, where the grammar finishes before `max_tokens`
/// does and this vocabulary has no end-of-generation token to end
/// on: a COMPLETE answer, reported as `Stop` rather than as an
/// error or as 8 tokens of whatever came next.
#[test]
fn a_completed_grammar_ends_the_private_decode_loop() {
    let render = |id: usize| char::from(b'a' + id as u8).to_string();
    let mut params = scripted_params(8);
    params.grammar = Some(std::sync::Arc::new(
        frink_models::grammar::Grammar::from_str_with_root(r#"root ::= "ab""#, "root")
            .expect("test grammar parses"),
    ));
    let (finish, ids, chunks) = run_scripted(&[2usize; 8], render, &params);
    assert_eq!(ids, vec![0, 1]);
    assert_eq!(chunks.concat(), "ab");
    assert_eq!(finish, FinishReason::Stop);
}

/// And a grammar this vocabulary cannot spell STOPS, with an error
/// naming the constraint -- rather than serving text that does not
/// satisfy the grammar the caller was told was applied.
#[test]
fn a_grammar_the_vocabulary_cannot_spell_fails_the_generation() {
    let render = |id: usize| char::from(b'a' + id as u8).to_string();
    let mut params = scripted_params(4);
    params.grammar = Some(std::sync::Arc::new(
        frink_models::grammar::Grammar::from_str_with_root(r#"root ::= "z""#, "root")
            .expect("test grammar parses"),
    ));
    let err =
        try_run_scripted_with_stops(&[2usize; 4], render, &params, StopTokens::from_eos(None))
            .expect_err("no token in this vocabulary renders as \"z\"");
    assert!(
        matches!(err, DecodeError::GrammarConstraint { .. }),
        "{err}"
    );
}

/// Layer 1: a stop *token* ends the answer, and the token itself
/// never appears in it -- the same treatment EOS already gets,
/// which is the point. A control token the client named is no more
/// part of the output than the end-of-sequence token is.
///
/// Confirmed to FAIL (runs to all 6 tokens, emitting "aabaab") when
/// the `is_stop_token` check is removed from `sample_until_stop`.
#[test]
fn a_token_level_stop_ends_generation_and_never_reaches_the_output() {
    let render = |id: usize| char::from(b'a' + id as u8).to_string();
    let script = [0usize, 0, 1, 0, 0, 1];

    let (finish, ids, chunks) = run_scripted(&script, render, &scripted_params(6));
    assert_eq!(finish, FinishReason::Length);
    assert_eq!(ids, script.to_vec());
    assert_eq!(chunks.concat(), "aabaab");

    let (finish, ids, chunks) = run_scripted(
        &script,
        render,
        &GenerationParams {
            stop_token_ids: vec![1],
            ..scripted_params(6)
        },
    );
    assert_eq!(finish, FinishReason::Stop);
    assert_eq!(ids, vec![0, 0], "the stop token is not part of the answer");
    assert_eq!(
        chunks.concat(),
        "aa",
        "the stop token must not be rendered into the output"
    );
}

/// The case layer 2 provably cannot cover: a control token that
/// renders as the empty string. The text scan has nothing to match
/// on, so only matching the id ends the answer.
#[test]
fn a_stop_token_that_renders_as_nothing_is_still_a_stop() {
    // Token 1 detokenizes to "", as real special tokens can.
    let render = |id: usize| {
        if id == 1 {
            String::new()
        } else {
            char::from(b'a' + id as u8).to_string()
        }
    };
    let script = [0usize, 1, 0, 0];

    // The text layer alone: the stop string never appears, so
    // generation runs to its limit.
    let (finish, _, chunks) = run_scripted(
        &script,
        render,
        &GenerationParams {
            stop: vec!["<|end|>".to_string()],
            ..scripted_params(4)
        },
    );
    assert_eq!(finish, FinishReason::Length);
    assert_eq!(chunks.concat(), "aaa");

    // With the id resolved, it stops where it should.
    let (finish, ids, chunks) = run_scripted(
        &script,
        render,
        &GenerationParams {
            stop: vec!["<|end|>".to_string()],
            stop_token_ids: vec![1],
            ..scripted_params(4)
        },
    );
    assert_eq!(finish, FinishReason::Stop);
    assert_eq!(ids, vec![0]);
    assert_eq!(chunks.concat(), "a");
}

/// Layer 2: nothing that turns out to be part of the stop string
/// is ever emitted. `emit` is append-only -- SSE has no way to take
/// a chunk back -- so over-emitting is not a display glitch, it is
/// the stop sequence failing to do the one thing it promises.
///
/// The script spells "ab" (a partial match that is disproved) and
/// then "abc" (the real one), so the buffer has to hold, release,
/// and hold again.
#[test]
fn nothing_that_becomes_part_of_the_stop_is_ever_emitted() {
    let render = |id: usize| char::from(b'a' + id as u8).to_string();
    let script = [0usize, 1, 0, 1, 2, 0];
    let params = GenerationParams {
        stop: vec!["abc".to_string()],
        ..scripted_params(6)
    };

    let (finish, _, chunks) = run_scripted(&script, render, &params);
    assert_eq!(
        finish,
        FinishReason::StopSequence("abc".to_string()),
        "the reason names the stop that fired, not merely that one did"
    );
    assert_eq!(
        chunks.concat(),
        "ab",
        "the answer is everything before the stop, and nothing after it"
    );

    // Append-only means every intermediate state must already be a
    // prefix of that: emitting one character too many can never be
    // undone.
    let mut seen = String::new();
    for chunk in &chunks {
        seen.push_str(chunk);
        assert!(
            "ab".starts_with(&seen),
            "the stream ran ahead of the answer: {seen:?} (chunks: {chunks:?})"
        );
    }
}

/// A partial match that is disproved is released with the very
/// token that disproves it, not carried to the end of the answer.
///
/// The conservative alternative -- always withhold
/// `longest_stop - 1` bytes -- is equally safe and permanently
/// leaves the stream that many bytes behind the model, for a match
/// that in most chunks is not even beginning.
///
/// Confirmed to FAIL (first chunk is "a", not "abd") when
/// `partial_suffix_len` is replaced by that fixed hold-back.
#[test]
fn a_disproved_partial_is_released_by_the_token_that_disproves_it() {
    let render = |id: usize| char::from(b'a' + id as u8).to_string();
    // "a", "b" are held as a possible "abc"; "d" settles it.
    let script = [0usize, 1, 3, 0];
    let (_, _, chunks) = run_scripted(
        &script,
        render,
        &GenerationParams {
            stop: vec!["abc".to_string()],
            ..scripted_params(4)
        },
    );
    assert_eq!(chunks.concat(), "abda", "no output is lost");
    assert_eq!(
        chunks.first().map(String::as_str),
        Some("abd"),
        "the whole disproved partial goes out at once: {chunks:?}"
    );
}

#[test]
fn a_stop_sequence_that_does_match_truncates_output_before_it() {
    let decoder = small_decoder();
    let prompt = String::from_utf8(vec![1u8]).unwrap();

    // Discover what greedy decode actually produces, then use a
    // substring of it (starting after the first character, so at
    // least one character of real output precedes the match) as a
    // stop sequence guaranteed to match.
    let mut baseline = String::new();
    generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &greedy_params(20),
        None,
        None,
        None,
        None,
        None,
        |_, s| baseline.push_str(s),
    )
    .unwrap();
    let Some((cut, _)) = baseline.char_indices().nth(1) else {
        // Degenerate case for this decoder/seed: fewer than 2 chars
        // generated: nothing meaningful to truncate, skip.
        return;
    };
    // This decoder emits arbitrary bytes through `ServerTokenizer::
    // Byte`, so the tail can end in a U+FFFD that `Utf8Stream::flush`
    // produced -- a character whose remaining bytes never arrived
    // because generation hit `max_tokens` mid-sequence.
    //
    // That one is NOT matchable, and correctly so: while the loop is
    // running, those bytes may still be completed by the next token,
    // so the replacement does not exist yet. It is only knowable
    // once generation has ended, which is after every stop decision
    // has been made. Trimming it keeps this test about what it says
    // it is about -- a stop sequence that DOES match.
    let stop_str = baseline[cut..]
        .trim_end_matches(char::REPLACEMENT_CHARACTER)
        .to_string();
    if stop_str.is_empty() {
        return;
    }

    let mut truncated = String::new();
    let (finish, _rows, _ids, _usage) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &GenerationParams {
            priority: None,
            cache_salt: None,
            prompt_logprobs: None,
            reports: crate::token_probs::Reports::Nothing,
            reasoning: None,
            max_tokens: 20,
            sampling: SamplingParams::default(),
            seed: 1,
            n: 1,
            interleave_choices: false,
            logit_bias: crate::logit_bias::LogitBias::default(),
            keep_special_tokens: false,
            control_text: Default::default(),
            truncate_prompt_tokens: None,
            token_mask: crate::token_mask::TokenMask::default(),
            stop: vec![stop_str.clone()],
            stop_token_ids: Vec::new(),
            grammar: None,
            grammar_type: crate::grammar_request::GrammarType::User,
            cancel: None,
            serving: None,
            live: None,
            ignore_eos: false,
            reasoning_budget: crate::reasoning_budget::ReasoningBudget::Unrestricted,
            lora: None,
        },
        None,
        None,
        None,
        None,
        None,
        |_, s| truncated.push_str(s),
    )
    .unwrap();

    assert_eq!(finish[0].0, FinishReason::StopSequence(stop_str));
    assert_eq!(truncated, baseline[..cut]);
}
