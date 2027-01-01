use super::*;

use crate::server_draft::{DraftKind, ModelDraft, ServerDraft};

/// One layer of `tiny_decoder`'s two, same seed: right often enough to
/// be accepted and wrong often enough to be cut.
fn partial_draft() -> ServerDraft {
    partial_draft_of(test_dense_fixture())
}

/// One layer of the decoder `cfg` makes.
pub(super) fn partial_draft_of(cfg: frink_models::ModelConfig) -> ServerDraft {
    let vocab = cfg.vocab_size;
    ServerDraft::from(ModelDraft {
        kind: DraftKind::Model(frink_models::DraftWeights::new(Decoder::new_random_small(
            cfg, 1, vocab,
        ))),
        max: 4,
        p_min: 0.0,
    })
}

pub(super) fn paged_store(decoder: &Decoder) -> PagedKvConfig {
    PagedKvConfig {
        store: Arc::new(frink_core::cache::SharedPagedKv::new(
            decoder.layers.len(),
            /* block_size = */ 4,
            /* blocks_per_layer = */ 256,
            decoder.config.n_kv_heads,
            decoder.config.head_dim,
        )),
        queue_wait: std::time::Duration::ZERO,
        radix: None,
        anchor_token: None,
        slide_interval: crate::policy::pool_budget::DEFAULT_SWA_EVICTION_INTERVAL,
    }
}

pub(super) fn sampled_params(max_tokens: usize, seed: u64) -> GenerationParams {
    let mut p = greedy_params(max_tokens, seed);
    p.sampling.temperature = 0.8;
    p
}

/// Every row of a continuous batch speculates, and the answer is the
/// one each request gets decoded alone: greedy and seeded sampling,
/// with a draft model and with prompt lookup, on contiguous and on
/// paged KV. Three requests at once, so blocks of different lengths
/// share one verify forward.
#[test]
fn a_speculating_batch_answers_as_each_request_alone() {
    let decoder = tiny_decoder();
    let jobs: Vec<(Vec<usize>, GenerationParams)> = vec![
        (vec![1, 2, 3, 1, 2, 3], greedy_params(24, 7)),
        (vec![4, 5], sampled_params(20, 11)),
        (vec![9, 8, 9, 8, 9], greedy_params(16, 3)),
    ];
    let reference: Vec<Vec<usize>> = jobs
        .iter()
        .map(|(p, par)| sequential_ids(&decoder, p, par))
        .collect();

    let mut cut = false;
    for paged in [false, true] {
        for draft in [Some(partial_draft()), None] {
            let store = paged.then(|| paged_store(&decoder));
            let free_before = store.as_ref().map(|s| s.store.free_groups());
            let config = BatcherConfig {
                prefill_chunk: 1,
                ..BatcherConfig::default()
            };
            let ceiling = Arc::new(ContextCeiling::new(
                config.max_context,
                frink_models::KvShape::host(&decoder.config),
            ));
            let batcher = ContinuousBatcher::spawn_with_ceiling(
                Arc::clone(&decoder),
                identity_decode(),
                config,
                ceiling,
                store.clone(),
                draft,
            );
            let barrier = Arc::new(Barrier::new(jobs.len()));
            let threads: Vec<_> = jobs
                .iter()
                .cloned()
                .map(|(prompt, par)| {
                    let batcher = batcher.clone();
                    let barrier = Arc::clone(&barrier);
                    thread::spawn(move || {
                        barrier.wait();
                        batcher
                            .generate(prompt, par, StopTokens::default())
                            .expect("batch generate")
                    })
                })
                .collect();
            for (i, t) in threads.into_iter().enumerate() {
                let (finish, ids, _text, usage) = t.join().unwrap();
                assert_eq!(
                    ids, reference[i],
                    "request {i} (paged: {paged}) changed by speculation"
                );
                assert_eq!(finish, FinishReason::Length);
                let drafted = usage.draft_tokens.unwrap_or(0);
                let accepted = usage.accepted_draft_tokens.unwrap_or(0);
                cut |= accepted > 0 && drafted > accepted;
            }
            if let (Some(store), Some(before)) = (store, free_before) {
                // The rows are flushed after their replies; give the
                // worker its tick.
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                while store.store.free_groups() != before {
                    assert!(std::time::Instant::now() < deadline, "a page leaked");
                    thread::yield_now();
                }
            }
        }
    }
    assert!(
        cut,
        "no request both accepted and rejected a draft, so settling a block was not tested"
    );
}

/// A row that drafts reports it in `usage`, as on the private loop, and
/// one that never drafted reports nothing: a zero would read as "the
/// drafter was useless".
#[test]
fn a_batched_row_reports_its_speculation_only_when_it_drafted() {
    let decoder = tiny_decoder();
    let config = BatcherConfig {
        prefill_chunk: 1,
        ..BatcherConfig::default()
    };
    let ceiling = Arc::new(ContextCeiling::new(
        config.max_context,
        frink_models::KvShape::host(&decoder.config),
    ));
    let batcher = ContinuousBatcher::spawn_with_ceiling(
        Arc::clone(&decoder),
        identity_decode(),
        config,
        ceiling,
        None,
        Some(partial_draft()),
    );
    let (_, ids, _, usage) = batcher
        .generate(vec![1, 2, 3], greedy_params(24, 7), StopTokens::default())
        .expect("generates");
    assert!(usage.draft_tokens.is_some_and(|d| d > 0), "{usage:?}");
    assert!(usage.acceptance_length.is_some());

    // One token: no room to draft.
    let (_, _, _, usage) = batcher
        .generate(vec![1, 2, 3], greedy_params(1, 7), StopTokens::default())
        .expect("generates");
    assert_eq!(usage.draft_tokens, None, "{usage:?}");
    assert_eq!(ids.len(), 24);
}

fn fixture(name: &str) -> String {
    format!(
        "{}/../frink-models/tests/fixtures/{name}_tiny.gguf",
        env!("CARGO_MANIFEST_DIR")
    )
}

/// The target and draft `dflash_graphs.rs` holds to libllama.
fn dflash_pair() -> (Arc<Decoder>, ServerDraft) {
    let path = fixture("dflash_target");
    let file = frink_gguf::GgufFile::open(&path).expect("fixture opens");
    let mut cfg = frink_models::ModelConfig::from_gguf(&file).expect("fixture config");
    cfg.kv_types = frink_core::kv_store::KvDtype::F32.into();
    let decoder = Arc::new(Decoder::from_gguf(&path, cfg).expect("fixture loads"));
    let draft = crate::server_draft::configure(
        crate::server_draft::Asked {
            path: Some(fixture("dflash2_draft")),
            max: Some("4".into()),
            ..Default::default()
        },
        None,
        crate::server_draft::DraftTarget::Decoder(&decoder),
        crate::server_draft::Deployment::default(),
    )
    .expect("loads")
    .expect("configured");
    assert!(matches!(
        draft.model.as_ref().unwrap().kind,
        DraftKind::DFlash(_)
    ));
    (decoder, draft)
}

/// A DFlash draft in the continuous batch: each row taps the target's
/// layer inputs on its prompt and on every verify forward, and drafts
/// from the context before its newest token. The answers are each
/// request's alone, greedy and seeded, on the pair `dflash_graphs.rs`
/// holds to libllama.
#[test]
fn a_dflash_draft_in_the_batch_answers_as_each_request_alone() {
    let (decoder, draft) = dflash_pair();

    // `dflash_graphs.rs`'s ACCEPTING_PROMPT first: the random fixture
    // draft is right on it at least once.
    let jobs = vec![
        (vec![21, 22, 11, 16, 47, 20], greedy_params(40, 7)),
        (vec![3, 7, 11, 19, 23, 5], sampled_params(24, 11)),
        (vec![9, 8, 9, 8, 9], greedy_params(30, 3)),
    ];
    assert_each_answers_as_alone("dflash", decoder, draft, jobs);
}

/// `--spec-type draft-dspark`, on every draft `dflash_graphs.rs` holds to
/// libllama.
#[test]
fn a_dspark_draft_in_the_batch_answers_as_each_request_alone() {
    for name in [
        "dspark_confidence_draft",
        "dspark_bonus_draft",
        "dspark_masks_draft",
    ] {
        let asked = crate::server_draft::Asked {
            types: Some("draft-dspark".into()),
            path: Some(fixture(name)),
            max: Some("5".into()),
            ..Default::default()
        };
        let (decoder, draft) = drafted_model("dflash_target", asked);
        assert_each_answers_as_alone(name, decoder, draft, mixed_jobs());
    }
}

/// `--spec-type draft-mtp`: the model's own head, on every family
/// `mtp_graphs.rs` holds to libllama. The recurrent ones (`qwen35*`,
/// `qwen3next`) undo a rejected block from a checkpoint.
///
/// Sabotage: in `settle`, drop the recurrent arm's `undo`; red.
#[test]
fn an_mtp_head_in_the_batch_answers_as_each_request_alone() {
    for name in [
        "cohere2moe_mtp",
        "glm4moe_mtp",
        "mellum_mtp",
        "qwen35_mtp",
        "qwen35_mtp_head",
        "qwen35moe_mtp",
        "qwen3next_mtp",
    ] {
        let (decoder, draft) = mtp_model(name);
        assert_each_answers_as_alone(name, decoder, draft, mixed_jobs());
    }
}

/// `--spec-type draft-eagle3`, on every draft `eagle3_graphs.rs` holds to
/// libllama.
///
/// Sabotage: in `eagle3::forward`'s `truncate`, keep one row more; red.
#[test]
fn an_eagle3_draft_in_the_batch_answers_as_each_request_alone() {
    for name in ["eagle3_draft", "eagle3_own_draft", "eagle3_residual_draft"] {
        let asked = crate::server_draft::Asked {
            types: Some("draft-eagle3".into()),
            path: Some(fixture(name)),
            ..Default::default()
        };
        let (decoder, draft) = drafted_model("dflash_target", asked);
        assert_each_answers_as_alone(name, decoder, draft, mixed_jobs());
    }
}

fn mixed_jobs() -> Vec<(Vec<usize>, GenerationParams)> {
    (0..12usize)
        .map(|i| {
            let prompt = (0..6).map(|j| 1 + (i * 7 + j * 11) % 40).collect();
            let params = match i % 3 {
                2 => sampled_params(24, i as u64),
                _ => greedy_params(24, i as u64),
            };
            (prompt, params)
        })
        .collect()
}

fn mtp_model(name: &str) -> (Arc<Decoder>, ServerDraft) {
    let asked = crate::server_draft::Asked {
        types: Some("draft-mtp".into()),
        ..Default::default()
    };
    drafted_model(name, asked)
}

fn drafted_model(name: &str, asked: crate::server_draft::Asked) -> (Arc<Decoder>, ServerDraft) {
    let path = fixture(name);
    let file = frink_gguf::GgufFile::open(&path).expect("fixture opens");
    let mut cfg = frink_models::ModelConfig::from_gguf(&file).expect("fixture config");
    cfg.kv_types = frink_core::kv_store::KvDtype::F32.into();
    let decoder = Arc::new(Decoder::from_gguf(&path, cfg).expect("fixture loads"));
    let draft = crate::server_draft::configure(
        asked,
        Some(&path),
        crate::server_draft::DraftTarget::Decoder(&decoder),
        crate::server_draft::Deployment::default(),
    )
    .expect("loads")
    .expect("configured");
    (decoder, draft)
}

/// Runs `jobs` at once: each answer is the request's alone, and some block
/// was accepted in part, so that a rejection was undone. On the host: a draft
/// is verified as a block of rows, and only the CPU's kernels give a block the
/// bits of the same tokens one at a time. On Metal the two are up to 1e-2
/// apart, more than these small models' near ties (#1243).
fn assert_each_answers_as_alone(
    what: &str,
    decoder: Arc<Decoder>,
    draft: ServerDraft,
    jobs: Vec<(Vec<usize>, GenerationParams)>,
) {
    let _host = frink_core::weight_matrix::HostScope::new();
    let reference: Vec<Vec<usize>> = jobs
        .iter()
        .map(|(p, par)| sequential_ids(&decoder, p, par))
        .collect();

    let config = BatcherConfig {
        prefill_chunk: 2,
        on_host: true,
        ..BatcherConfig::default()
    };
    let ceiling = Arc::new(ContextCeiling::new(
        config.max_context,
        frink_models::KvShape::host(&decoder.config),
    ));
    let batcher = ContinuousBatcher::spawn_with_ceiling(
        Arc::clone(&decoder),
        identity_decode(),
        config,
        ceiling,
        None,
        Some(draft),
    );
    let barrier = Arc::new(Barrier::new(jobs.len()));
    let threads: Vec<_> = jobs
        .iter()
        .cloned()
        .map(|(prompt, par)| {
            let batcher = batcher.clone();
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                batcher
                    .generate(prompt, par, StopTokens::default())
                    .expect("batch generate")
            })
        })
        .collect();
    let mut cut = false;
    for (i, t) in threads.into_iter().enumerate() {
        let (_, ids, _, usage) = t.join().unwrap();
        assert_eq!(
            ids, reference[i],
            "{what}: request {i} changed by the draft"
        );
        let drafted = usage.draft_tokens.unwrap_or(0);
        let accepted = usage.accepted_draft_tokens.unwrap_or(0);
        cut |= accepted > 0 && drafted > accepted;
        if accepted > 0 {
            let rates = usage
                .draft_accept_rate_per_position
                .clone()
                .expect("per-position rates");
            assert!(
                rates[0] > 0.0 && rates.iter().all(|r| (0.0..=1.0).contains(r)),
                "{rates:?}"
            );
        }
    }
    assert!(
        cut,
        "{what}: no request both accepted and rejected a draft, so this proves nothing"
    );
}

/// Several answers to one prompt each draft from a DFlash context that has
/// read it.
///
/// Sabotage: `for_row` for a DFlash drafter in `RowDrafter::another`; the
/// copies have not read the prompt and draft nothing.
#[test]
fn every_answer_of_a_prompt_drafts_with_dflash() {
    let (decoder, draft) = dflash_pair();
    let params = GenerationParams {
        n: 3,
        ..greedy_params(40, 7)
    };
    let prompt = vec![21usize, 22, 11, 16, 47, 20];
    let want = sequential_ids(&decoder, &prompt, &params);
    let config = BatcherConfig {
        prefill_chunk: 2,
        ..BatcherConfig::default()
    };
    let shape = frink_models::KvShape::host(&decoder.config);
    let batcher = ContinuousBatcher::spawn_with_ceiling(
        Arc::clone(&decoder),
        identity_decode(),
        config,
        Arc::new(ContextCeiling::new(None, shape)),
        None,
        Some(draft),
    );
    let none = None::<fn(usize, &str)>;
    let out = batcher
        .generate_choices(prompt, params, StopTokens::default(), none)
        .unwrap();
    for (i, choice) in out.choices.iter().enumerate() {
        assert_eq!(choice.ids, want, "answer {i}");
        // Greedy rows are one row three times, drafts included.
        let drafted = |c: &super::super::config::Finished| (c.rounds.drafted, c.rounds.accepted);
        assert_eq!(drafted(choice), drafted(&out.choices[0]), "answer {i}");
        assert!(choice.rounds.accepted > 0, "answer {i}");
    }
}

/// The id the grammar tests end a turn on.
const EOS: usize = 31;

/// A request whose grammar binds from the first token, or from the
/// first `C` on: the two ways a grammar's state moves inside a block.
fn with_grammar(mut p: GenerationParams, src: &str, trigger: Option<&str>) -> GenerationParams {
    use frink_models::grammar::{Grammar, LazyTriggers};
    let mut g = Grammar::from_str_with_root(src, "root").expect("parses");
    if let Some(word) = trigger {
        let triggers = LazyTriggers::new().with_word(word).expect("compiles");
        g = g.into_lazy(triggers).expect("has a trigger");
        p.grammar_type = crate::grammar_request::GrammarType::ToolCalls;
    }
    p.grammar = Some(Arc::new(g));
    p
}

/// One request decoded a token at a time, with no drafter and no batch.
fn undrafted(
    decoder: &Decoder,
    prompt: &[usize],
    params: &GenerationParams,
) -> (FinishReason, Vec<usize>, String) {
    let mut caches = decoder.config.new_kv_caches();
    let mut logits = Vec::new();
    for (pos, &t) in prompt.iter().enumerate() {
        logits = decoder.forward_token(t, pos, &mut caches);
    }
    let mut text = String::new();
    let (finish, ids, _, _) = crate::sampling_loop::sample_until_stop(
        logits,
        prompt.len(),
        prompt,
        &StopTokens::from_eos(Some(EOS)),
        params,
        |ids| identity_decode()(ids),
        &mut |t: usize, pos: usize| decoder.forward_token(t, pos, &mut caches),
        |s| text.push_str(s),
        &|id| identity_decode_text(&[id]),
        0,
    )
    .expect("these grammars can always go on");
    (finish, ids, text)
}

/// A verify block's rows have the bits of single steps on this decoder,
/// on this host. Without that a drafted answer may differ from an
/// undrafted one with no fault in the drafting (ADR 0009, #905), so the
/// comparison below would prove nothing.
fn assert_blocks_have_the_bits_of_steps(decoder: &Decoder) {
    use frink_models::MultiSeqKv;
    let tokens = [3usize, 17, 4, 30, 8, 8, 21, 2, 12];
    let mut steps = decoder.config.new_kv_caches();
    let want: Vec<Vec<f32>> = tokens
        .iter()
        .enumerate()
        .map(|(pos, &t)| decoder.forward_token(t, pos, &mut steps))
        .collect();
    for n in 1..=tokens.len() {
        let mut caches = vec![decoder.config.new_kv_caches()];
        let positions: Vec<usize> = (0..n).collect();
        let got = decoder
            .forward_multi_seq_lanes(
                &tokens[..n],
                &positions,
                &vec![0; n],
                &mut MultiSeqKv::Contiguous(&mut caches),
                &[],
            )
            .expect("no taps")
            .logits;
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                g.iter().zip(w).all(|(a, b)| a.to_bits() == b.to_bits()),
                "row {i} of a block of {n} differs from a single step"
            );
        }
    }
}

/// A row with a grammar drafts, and answers as it does alone and
/// undrafted: an eager grammar and a lazy one, greedy and seeded, with
/// a draft model and with prompt lookup, on contiguous and paged KV,
/// beside a row with no grammar.
#[test]
fn a_grammar_row_drafts_and_answers_as_it_does_undrafted() {
    // Bit for bit is the CPU kernels' promise, not the GPU's.
    let _host = frink_core::weight_matrix::HostScope::new();
    let decoder = one_kernel_decoder();
    assert_blocks_have_the_bits_of_steps(&decoder);
    let eager = r#"root ::= [A-PR-Z]+"#;
    let lazy = r#"root ::= "C" [A-M] [A-PR-Z]*"#;
    let jobs: Vec<(Vec<usize>, GenerationParams)> = (0..8u64)
        .flat_map(|seed| {
            let prompt = vec![1 + seed as usize, 2, 3, 1 + seed as usize, 2, 3];
            [
                (
                    prompt.clone(),
                    with_grammar(greedy_params(40, seed), eager, None),
                ),
                (
                    prompt.clone(),
                    with_grammar(greedy_params(40, seed), lazy, Some("C")),
                ),
                (
                    prompt.clone(),
                    with_grammar(sampled_params(40, seed), lazy, Some("C")),
                ),
                (prompt, sampled_params(40, seed)),
            ]
        })
        .collect();
    let reference: Vec<_> = jobs
        .iter()
        .map(|(p, par)| undrafted(&decoder, p, par))
        .collect();
    let bound = jobs
        .iter()
        .zip(&reference)
        .filter(|((_, p), (_, _, text))| p.grammar.is_some() && text.contains('C'))
        .count();
    assert!(bound > 8, "only {bound} answers reached the trigger");

    for paged in [false, true] {
        for draft in [Some(partial_draft_of(one_kernel_config())), None] {
            let label = format!("paged: {paged}, model: {}", draft.is_some());
            let config = BatcherConfig {
                prefill_chunk: 1,
                ..BatcherConfig::default()
            };
            let ceiling = Arc::new(ContextCeiling::new(
                config.max_context,
                frink_models::KvShape::host(&decoder.config),
            ));
            let batcher = ContinuousBatcher::spawn_with_ceiling(
                Arc::clone(&decoder),
                identity_decode(),
                config,
                ceiling,
                paged.then(|| paged_store(&decoder)),
                draft,
            );
            let (mut accepted, mut rejected) = (0, 0);
            for (batch, want) in jobs.chunks(4).zip(reference.chunks(4)) {
                let threads: Vec<_> = batch
                    .iter()
                    .cloned()
                    .map(|(prompt, par)| {
                        let batcher = batcher.clone();
                        thread::spawn(move || {
                            batcher
                                .generate(prompt, par, StopTokens::from_eos(Some(EOS)))
                                .expect("batch generate")
                        })
                    })
                    .collect();
                for ((t, want), (_, par)) in threads.into_iter().zip(want).zip(batch) {
                    let (finish, ids, text, usage) = t.join().unwrap();
                    assert_eq!(&(finish, ids, text), want, "{label}");
                    if par.grammar.is_some() {
                        let a = usage.accepted_draft_tokens.unwrap_or(0);
                        accepted += a;
                        rejected += usage.draft_tokens.unwrap_or(0) - a;
                    }
                }
            }
            println!("{label}: accepted {accepted}, rejected {rejected}");
            assert!(
                accepted > 0 && rejected > 0,
                "{label}: no grammar row both accepted and rejected a draft"
            );
        }
    }
}

/// Nobody asked a recurrent target's batch to draft, and a rejected block
/// would cost it a second forward.
#[test]
fn a_recurrent_target_drafts_in_the_batch_only_when_told_to() {
    let (decoder, draft) = mtp_model("qwen35_mtp");
    let drafts = |draft| super::super::speculate::RowDrafter::for_row(draft, &decoder).is_some();
    assert!(drafts(Some(&draft)));
    assert!(!drafts(None));
}
