//! Several choices off one prefill, and speculation.

use super::*;

/// Which endings may be replayed to a LATER caller, enumerated so
/// the answer is on the record rather than inferred from whichever
/// handler happens to hold a cancel token (#57).
///
/// `Length` is on the completed side deliberately: `max_tokens` is
/// part of the response cache's key, so an answer truncated at the
/// budget is only ever replayed under the same budget that produced
/// it. `Cancelled` is the whole of the other side -- it kept the
/// tokens that had arrived, which answers the cancelled request and
/// truncates every other one.
#[test]
fn only_a_generation_that_reached_an_end_of_its_own_counts_as_completed() {
    for reason in [
        FinishReason::Stop,
        FinishReason::StopSequence("<END>".to_string()),
        FinishReason::Length,
    ] {
        assert!(
            reason.completed().is_some(),
            "{reason:?} produced the whole answer the request asked for"
        );
    }
    assert!(
        FinishReason::Cancelled.completed().is_none(),
        "a cancelled generation is a partial answer and may not be stored \
             for anybody else"
    );
}

/// The dedicated engines (Kimi, MLA, GLM-5.2) serve thinking
/// checkpoints and reported no `reasoning_tokens` at all (#681).
/// `Decoder` is an `Engine` too, so the same weights run through
/// both entry points and must price the thinking identically.
#[test]
fn a_dedicated_engine_prices_thinking_like_the_decoder_path() {
    let decoder = small_decoder();
    let mut params = greedy_params(6);
    params.reasoning = Some(crate::policy::parser::ReasoningFormat::Think);
    let prompt = "q<think>";
    let (.., engine) = generate_engine(
        &mut Stepper::new(&decoder),
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        prompt.into(),
        &params,
        None,
        |_| {},
    )
    .expect("engine path");
    let (.., private) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        prompt,
        &params,
        None,
        None,
        None,
        None,
        None,
        |_, _| {},
    )
    .expect("decoder path");
    let reasoning = |u: &Usage| {
        u.completion_tokens_details
            .as_ref()
            .map(|d| d.reasoning_tokens)
    };
    assert!(reasoning(&private).is_some(), "{private:?}");
    assert_eq!(reasoning(&private), Some(private.completion_tokens));
    assert_eq!(engine.completion_tokens, private.completion_tokens);
    assert_eq!(reasoning(&engine), reasoning(&private), "{engine:?}");
}

/// The server really speculates, and says so in `usage`.
///
/// What this test does NOT do is compare the speculative answer
/// against an unspeculated one, and the reason is worth stating:
/// there is no way to turn drafting off for one request without
/// changing something else about it. The first version used
/// `json_object` as the control and was wrong -- that turns on a
/// grammar, so it compared two different requests and the text
/// differed for that reason rather than because speculation had
/// changed anything.
///
/// The equivalence claim is proven where it can be proven cleanly:
/// `sampling_loop::speculation_changes_the_forward_count_and_not_
/// the_answer` runs the same scripted engine with three drafters
/// and demands identical ids and text, and the KV seam's own test
/// pins a batched forward against a per-token one at 1e-6. This
/// test covers what those cannot: that the wiring reaches a real
/// request at all.
/// The derived seeds do two things, and both need pinning: the
/// other choices must DIFFER from choice 0 (otherwise `n` returns
/// the same answer `k` times and buys nothing), and the whole set
/// must be REPRODUCIBLE (otherwise a seeded request is not seeded).
///
/// This is the test that catches a change to `seed + i`.
#[test]
fn the_derived_seeds_make_the_other_choices_differ_reproducibly() {
    let decoder = small_decoder();
    let prompt = "abcabcabcabcabcabc";
    let mut params = greedy_params(8);
    params.sampling.temperature = 1.0;
    params.n = 4;

    let run = || {
        let mut per_choice = vec![String::new(); 4];
        generate(
            &decoder,
            &ServerTokenizer::Byte,
            &StopTokens::default(),
            None,
            prompt,
            &params,
            None,
            None,
            None,
            None,
            None,
            |choice, s| per_choice[choice].push_str(s),
        )
        .expect("n = 4");
        per_choice
    };

    let first = run();
    let second = run();
    assert_eq!(
        first, second,
        "the same seeded request gave two different sets of choices"
    );
    assert!(
        first[1..].iter().any(|t| *t != first[0]),
        "every choice matched choice 0, so the derived seeds did nothing: {first:?}"
    );
}

/// **`n` > 1 prefills once and forks.** The acceptance number is
/// not wall clock, it is `prompt_tokens`: four choices of one
/// prompt must be billed for ONE prompt, because that is the only
/// thing the field buys. If this reads four times the `n = 1`
/// figure, the fork did not happen and the feature is a loop
/// (`bc5074aa:docs/plans/done/several-completions-per-request.md`).
#[test]
fn several_choices_prefill_the_prompt_once() {
    let decoder = small_decoder();
    let prompt = "abcabcabcabcabcabc";

    let mut one_text = String::new();
    let (one_finish, _rows, _ids, one_usage) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        prompt,
        &greedy_params(6),
        None,
        None,
        None,
        None,
        None,
        |_, s| one_text.push_str(s),
    )
    .expect("n = 1");
    assert_eq!(one_finish.len(), 1);

    let mut four = greedy_params(6);
    four.n = 4;
    let mut per_choice = vec![String::new(); 4];
    let (finishes, _rows, _ids, usage) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        prompt,
        &four,
        None,
        None,
        None,
        None,
        None,
        |choice, s| per_choice[choice].push_str(s),
    )
    .expect("n = 4");

    assert_eq!(finishes.len(), 4, "one finish reason per choice");
    // THE acceptance test: the prompt was prefilled once, so it is
    // billed once.
    assert_eq!(
        usage.prompt_tokens, one_usage.prompt_tokens,
        "n = 4 billed the prompt more than once, so the KV was not forked"
    );
    // And the completion side is the sum, not one choice's.
    assert_eq!(usage.completion_tokens, one_usage.completion_tokens * 4);
    for (i, text) in per_choice.iter().enumerate() {
        assert!(!text.is_empty(), "choice {i} produced nothing");
    }
}

/// Choice 0 is byte-identical to the single answer at the same
/// seed. That is what makes the derived seeds reproducible rather
/// than merely different: a caller can raise `n` without the answer
/// they already had changing underneath them.
///
/// **Sampled, not greedy, on purpose.** At temperature 0 the seed
/// cannot change anything.
///
/// This pins choice 0 ONLY, and deliberately: choice 0 runs on the
/// request's own `params`, so no change to the derivation can move
/// it -- confirmed by sabotage, `seed + i` shifted to `seed + i + 1`
/// leaves this green. The derivation itself is pinned by
/// [`the_derived_seeds_make_the_other_choices_differ_reproducibly`],
/// which is the test that goes red for that mutation.
#[test]
fn choice_zero_is_the_answer_n_equals_one_would_have_given() {
    let decoder = small_decoder();
    let prompt = "abcabcabcabcabcabc";
    let sampled = |max_tokens: usize| {
        let mut p = greedy_params(max_tokens);
        p.sampling.temperature = 1.0;
        p
    };

    let mut one = String::new();
    generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        prompt,
        &sampled(6),
        None,
        None,
        None,
        None,
        None,
        |_, s| one.push_str(s),
    )
    .expect("n = 1");

    let mut three = sampled(6);
    three.n = 3;
    let mut per_choice = vec![String::new(); 3];
    generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        prompt,
        &three,
        None,
        None,
        None,
        None,
        None,
        |choice, s| per_choice[choice].push_str(s),
    )
    .expect("n = 3");

    assert_eq!(
        per_choice[0], one,
        "choice 0 must be the answer n = 1 gives at the same seed"
    );
}

#[test]
fn the_server_speculates_and_reports_it() {
    // About a KV cache in host memory; Metal attention keeps it on the device.
    let _host = frink_core::weight_matrix::HostScope::new();
    let decoder = small_decoder();
    let params = greedy_params(24);

    // Repetition is what a prompt-lookup drafter matches on, and
    // the byte tokenizer makes the text the token ids.
    let mut text = String::new();
    let (finish, _rows, _ids, usage) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        "abcabcabcabcabcabcabcabcabcabcabcabc",
        &params,
        None,
        None,
        None,
        None,
        None,
        |_, s| text.push_str(s),
    )
    .expect("speculative");

    assert_eq!(finish[0].0, FinishReason::Length);
    assert_eq!(usage.completion_tokens, 24);
    assert!(
        usage.draft_tokens.is_some_and(|d| d > 0),
        "a repetitive prompt drafted nothing, so this test proves nothing"
    );
    assert!(
        usage.accepted_draft_tokens.is_some_and(|a| a > 0),
        "nothing was accepted, so no forward was saved"
    );
    // The per-position rate is filled, a rate, and accepted somewhere.
    let rates = usage
        .draft_accept_rate_per_position
        .clone()
        .expect("per-position rates");
    assert!(!rates.is_empty(), "drafted, yet no position reported");
    assert!(rates.iter().all(|r| (0.0..=1.0).contains(r)), "{rates:?}");
    assert!(
        rates[0] > 0.0,
        "accepted drafts, yet position 0 never was: {rates:?}"
    );
    // Tokens per forward: 1.0 is "speculation bought nothing".
    let speedup = usage.acceptance_length.expect("acceptance length");
    assert!(
        speedup > 1.0,
        "speculation saved no forwards (tokens per forward {speedup})"
    );

    // A request with no room to draft reports NOTHING rather than
    // zeros: an absent field reads as "this request did not
    // speculate", where a zero reads as "the drafter was useless".
    //
    // One token is the case where the budget guard forbids
    // drafting outright -- a block always commits its accepted
    // drafts PLUS one, so a round needs at least two tokens of
    // room. That guard is also what keeps `max_tokens` honest, and
    // it is the bug this row's loop test caught.
    //
    // Note the prompt is repetitive here too: the drafter would
    // happily propose from it, and does not get the chance.
    let single = greedy_params(1);
    let mut one_text = String::new();
    let (_, _rows, _ids, one_usage) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        "abcabcabcabcabcabcabcabcabcabcabcabc",
        &single,
        None,
        None,
        None,
        None,
        None,
        |_, s| one_text.push_str(s),
    )
    .expect("single token");
    assert_eq!(one_usage.completion_tokens, 1);
    assert!(
        one_usage.draft_tokens.is_none(),
        "a request with no room to draft must not report speculation"
    );
}

/// A batch of `k` tokens leaves the cache exactly where feeding
/// them one at a time would, and hands back one row per token.
/// Both halves matter: the rows are what verification reads, and
/// the cache state is what the next step continues from.
#[test]
fn step_batch_matches_stepping_one_token_at_a_time() {
    let decoder = small_decoder();
    let tokens = [1usize, 5, 9, 2];

    let mut batched = Kv::Contiguous(decoder.config.new_kv_caches());
    let rows = batched
        .step_batch(&decoder, &tokens, 0)
        .expect("a contiguous store speculates");
    assert_eq!(rows.len(), tokens.len(), "one row per token");

    let mut stepped = Kv::Contiguous(decoder.config.new_kv_caches());
    let one_at_a_time: Vec<Vec<f32>> = tokens
        .iter()
        .enumerate()
        .map(|(pos, &t)| stepped.step(&decoder, t, pos))
        .collect();

    for (pos, (b, o)) in rows.iter().zip(one_at_a_time.iter()).enumerate() {
        assert_eq!(b.len(), o.len(), "row {pos} width");
        for (i, (x, y)) in b.iter().zip(o.iter()).enumerate() {
            // The measured batched-vs-sequential ulp, the same
            // bound `frink-models` pins that difference at.
            assert!(
                (x - y).abs() < 1e-6,
                "row {pos} logit {i}: batched={x} sequential={y}"
            );
        }
    }
}

/// `--model-draft`: a drafter changes how many forwards an answer
/// costs and not the answer. The control is the same request drafted
/// by prompt lookup, which is lossless too, over a prompt it finds no
/// match in, so any acceptance here is the model's. The drafter is
/// the target's own weights and drafts their argmax, so a greedy
/// request accepts every draft. A sampled one accepts some, at a
/// temperature low enough for these flat random rows, and is held to
/// the same text.
#[test]
fn a_draft_model_changes_the_forward_count_and_not_the_answer() {
    // About a KV cache in host memory; Metal attention keeps it on the device.
    let _host = frink_core::weight_matrix::HostScope::new();
    let decoder = small_decoder();
    let draft = crate::server_draft::ServerDraft::from(crate::server_draft::ModelDraft {
        kind: crate::server_draft::DraftKind::Model(frink_models::DraftWeights::new(
            small_decoder(),
        )),
        max: 4,
        p_min: 0.0,
    });
    let prompt = "The quick brown fox jumps over";
    let run = |params: &GenerationParams, draft: Option<&crate::server_draft::ServerDraft>| {
        let mut text = String::new();
        let (finish, _rows, _ids, usage) = generate(
            &decoder,
            &ServerTokenizer::Byte,
            &StopTokens::default(),
            None,
            prompt,
            params,
            None,
            None,
            None,
            None,
            draft,
            |_, s| text.push_str(s),
        )
        .expect("generates");
        (text, finish[0].0.clone(), usage)
    };
    let mut sampled = greedy_params(20);
    sampled.sampling.temperature = 0.1;
    sampled.seed = 7;
    let constrained = with_test_grammar(greedy_params(20), r"root ::= [^C]+");
    for params in [greedy_params(20), sampled, constrained] {
        let (plain, plain_finish, _) = run(&params, None);
        let (drafted, drafted_finish, usage) = run(&params, Some(&draft));
        assert_eq!(drafted, plain, "a drafter changed the answer");
        assert_eq!(drafted_finish, plain_finish);
        assert!(
            usage.accepted_draft_tokens.is_some_and(|a| a > 0),
            "the draft model was never accepted, so this proves nothing: {usage:?}"
        );
        if params.sampling.temperature > 0.0 {
            assert!(
                usage.accepted_draft_tokens < usage.draft_tokens,
                "every draft was the draw, so sampling was not tested: {usage:?}"
            );
        }
    }
}

/// A recurrent target speculates too: the default prompt-lookup
/// drafter's blocks are verified, a rejection restores the caches'
/// checkpoint and replays the committed tokens, and the answer is
/// plain greedy decoding's. It used to skip every block, since a
/// recurrent state cannot be truncated.
#[test]
fn a_recurrent_target_speculates_and_answers_as_plain_decoding() {
    // Prompts on which the lookup drafter is right for part of a
    // block, so the replay after a restore has tokens to replay.
    for (name, prompt_ids) in [
        ("mamba2", [32usize, 7, 18, 9, 40, 22, 31, 16]),
        ("qwen35", [11, 29, 21, 26, 13, 47, 22, 12]),
        ("jamba", [44, 18, 20, 42, 35, 41, 17, 19]),
    ] {
        let path = format!(
            "{}/../frink-models/tests/fixtures/{name}_tiny.gguf",
            env!("CARGO_MANIFEST_DIR")
        );
        let file = frink_gguf::GgufFile::open(&path).expect("fixture opens");
        let mut cfg = frink_models::ModelConfig::from_gguf(&file).expect("fixture config");
        cfg.kv_types = frink_core::kv_store::KvDtype::F32.into();
        let decoder = Decoder::from_gguf(&path, cfg).expect("fixture loads");
        assert!(decoder.config.has_recurrent_layers(), "{name}");

        // Byte ids are token ids, all inside the fixture's 48.
        let prompt: String = prompt_ids.iter().map(|&b| b as u8 as char).collect();
        let n = 64;

        // Without a grammar, and with one that forbids tokens the
        // model would draw: its parse has to come through every
        // restore and replay.
        let free = greedy_params(n);
        let constrained = with_test_grammar(free.clone(), r"root ::= [^\x1a]+");
        let mut answers = Vec::new();
        for params in [free, constrained] {
            let mut caches = decoder.config.new_kv_caches();
            let logits = decoder
                .forward_batch(&prompt_ids, 0, &mut caches)
                .pop()
                .expect("a row");
            let mut want = String::new();
            crate::sampling_loop::sample_until_stop(
                logits,
                prompt_ids.len(),
                &prompt_ids,
                &StopTokens::default(),
                &params,
                |ids| ServerTokenizer::Byte.decode_bytes(ids),
                &mut |t: usize, pos: usize| decoder.forward_token(t, pos, &mut caches),
                |s| want.push_str(s),
                &|id| ServerTokenizer::Byte.decode(&[id]),
                0,
            )
            .expect("plain decoding");

            let mut text = String::new();
            let (_finish, _rows, _ids, usage) = generate(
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
                |_, s| text.push_str(s),
            )
            .expect("generates");
            let label = format!("{name}, grammar: {}", params.grammar.is_some());
            assert_eq!(text, want, "{label}: speculation changed the answer");
            let drafted = usage.draft_tokens.unwrap_or(0);
            let accepted = usage.accepted_draft_tokens.unwrap_or(0);
            assert!(
                accepted > 0 && drafted > accepted,
                "{label}: no block was both accepted from and rejected, so the replay \
                     never ran: {usage:?}"
            );
            answers.push(text);
        }
        assert_ne!(answers[0], answers[1], "{name}: the grammar never bound");
    }
}

/// A DFlash `--model-draft` on the server: fed the target's layer
/// inputs from the prompt on, it changes how many forwards an
/// answer costs and not the answer, greedy or sampled. The fixtures
/// are the pair `tests/dflash_graphs.rs` holds to libllama.
#[test]
fn a_dflash_draft_changes_the_forward_count_and_not_the_answer() {
    let asked = crate::server_draft::Asked {
        path: Some(fixture_path("dflash2_draft")),
        max: Some("4".into()),
        ..Default::default()
    };
    // `dflash_graphs.rs`'s ACCEPTING_PROMPT, inside the fixture's 48
    // tokens: one on which the random draft is right at least once.
    let prompts = ["\u{15}\u{16}\u{b}\u{10}\u{2f}\u{14}".to_string()];
    assert_drafting_keeps_the_answer("dflash_target", asked, &prompts);
}

/// `--spec-type draft-mtp` on the private loop, over the families
/// `tests/mtp_graphs.rs` holds to libllama.
#[test]
fn an_mtp_head_changes_the_forward_count_and_not_the_answer() {
    let prompts = token_prompts();
    for name in ["glm4moe_mtp", "mellum_mtp", "qwen35_mtp", "qwen3next_mtp"] {
        let asked = crate::server_draft::Asked {
            types: Some("draft-mtp".into()),
            ..Default::default()
        };
        assert_drafting_keeps_the_answer(name, asked, &prompts);
    }
}

/// `--spec-type draft-eagle3` on the private loop.
#[test]
fn an_eagle3_draft_changes_the_forward_count_and_not_the_answer() {
    let prompts = token_prompts();
    for name in ["eagle3_draft", "eagle3_own_draft"] {
        let asked = crate::server_draft::Asked {
            types: Some("draft-eagle3".into()),
            path: Some(fixture_path(name)),
            ..Default::default()
        };
        assert_drafting_keeps_the_answer("dflash_target", asked, &prompts);
    }
}

/// `--spec-type draft-dspark` on the private loop.
#[test]
fn a_dspark_draft_changes_the_forward_count_and_not_the_answer() {
    let prompts = token_prompts();
    for name in ["dspark_confidence_draft", "dspark_masks_draft"] {
        let asked = crate::server_draft::Asked {
            types: Some("draft-dspark".into()),
            path: Some(fixture_path(name)),
            ..Default::default()
        };
        assert_drafting_keeps_the_answer("dflash_target", asked, &prompts);
    }
}

fn token_prompts() -> Vec<String> {
    (0..36u32)
        .map(|i| {
            (0..6)
                .map(|j| char::from_u32(1 + (i * 7 + j * 11) % 40).unwrap())
                .collect()
        })
        .collect()
}

fn fixture_path(name: &str) -> String {
    format!(
        "{}/../frink-models/tests/fixtures/{name}_tiny.gguf",
        env!("CARGO_MANIFEST_DIR")
    )
}

/// Greedy, sampled and under a grammar, with and without the drafter; each
/// way some draft of `prompts` must be accepted.
fn assert_drafting_keeps_the_answer(
    target: &str,
    asked: crate::server_draft::Asked,
    prompts: &[String],
) {
    let path = fixture_path(target);
    let file = frink_gguf::GgufFile::open(&path).expect("fixture opens");
    let mut cfg = frink_models::ModelConfig::from_gguf(&file).expect("fixture config");
    cfg.kv_types = frink_core::kv_store::KvDtype::F32.into();
    let decoder = Decoder::from_gguf(&path, cfg).expect("fixture loads");
    // Byte ids are token ids.
    let tokenizer = ServerTokenizer::Byte;
    let draft = crate::server_draft::configure(
        asked,
        Some(&path),
        crate::server_draft::DraftTarget::Decoder(&decoder),
        crate::server_draft::Deployment::default(),
    )
    .expect("loads")
    .expect("configured");
    let run = |prompt: &str,
               params: &GenerationParams,
               draft: Option<&crate::server_draft::ServerDraft>| {
        let mut text = String::new();
        let (finish, _rows, _ids, usage) = generate(
            &decoder,
            &tokenizer,
            &StopTokens::default(),
            None,
            prompt,
            params,
            None,
            None,
            None,
            None,
            draft,
            |_, s| text.push_str(s),
        )
        .expect("generates");
        (text, finish[0].0.clone(), usage)
    };
    let mut sampled = greedy_params(40);
    sampled.sampling.temperature = 0.8;
    sampled.seed = 7;
    let constrained = with_test_grammar(greedy_params(40), r"root ::= [^\x05\x10]+");
    for (way, params) in [greedy_params(40), sampled, constrained].iter().enumerate() {
        let mut accepted = 0;
        for prompt in prompts {
            let (plain, plain_finish, _) = run(prompt, params, None);
            let (drafted, drafted_finish, usage) = run(prompt, params, Some(&draft));
            assert_eq!(
                drafted, plain,
                "{target} {way}: the draft changed the answer"
            );
            assert_eq!(drafted_finish, plain_finish, "{target} {way}");
            accepted += usage.accepted_draft_tokens.unwrap_or(0);
        }
        assert!(
            accepted > 0,
            "{target} {way}: no draft was accepted, so this proves nothing"
        );
    }
}

/// Rejecting a draft means the rows it wrote are gone, and the
/// store continues as if they never happened. Checked by walking
/// the same tokens again after the rollback and demanding the same
/// logits: a stale row left behind would change them.
#[test]
fn a_store_behind_the_position_refuses_a_speculative_batch() {
    // The Metal private path keeps KV on the device, so the host
    // caches can trail `pos`. A batch there could not be rolled
    // back, so it must not be written at all.
    let decoder = small_decoder();
    let mut kv = Kv::Contiguous(decoder.config.new_kv_caches());
    kv.step_batch(&decoder, &[1, 5], 0).expect("in step");
    assert!(kv.step_batch(&decoder, &[9, 2], 3).is_none());
    assert!(kv.step_batch(&decoder, &[9, 2], 2).is_some());
}

#[test]
fn truncate_to_undoes_the_rows_a_rejected_draft_wrote() {
    let decoder = small_decoder();
    let committed = [1usize, 5];
    let draft = [9usize, 2];

    let mut kv = Kv::Contiguous(decoder.config.new_kv_caches());
    kv.step_batch(&decoder, &committed, 0).expect("committed");
    let after_commit = kv
        .step_batch(&decoder, &draft, committed.len())
        .expect("draft");

    // Reject the whole draft.
    assert!(
        kv.truncate_to(&decoder, committed.len()),
        "a contiguous store rolls back"
    );

    // Feeding the same draft again must land on the same rows.
    let again = kv
        .step_batch(&decoder, &draft, committed.len())
        .expect("draft again");
    for (pos, (a, b)) in after_commit.iter().zip(again.iter()).enumerate() {
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                (x - y).abs() < 1e-6,
                "row {pos} logit {i} after rollback: {x} vs {y}"
            );
        }
    }
}

/// The gate is asked BEFORE anything is written. A store that
/// cannot roll back must not be speculated into at all, which is
/// why `step_batch` returns `None` rather than `truncate_to`
/// failing after the damage is done.
#[test]
fn a_contiguous_store_speculates_and_undoes_it() {
    let decoder = small_decoder();
    let mut kv = Kv::Contiguous(decoder.config.new_kv_caches());
    assert!(
        kv.step_batch(&decoder, &[1], 0).is_some(),
        "the contiguous arm serves speculation"
    );
    assert!(kv.truncate_to(&decoder, 0), "and can undo it");
}
