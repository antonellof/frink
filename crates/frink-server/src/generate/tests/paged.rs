//! The paged store: the same text, and every page returned.

use super::*;

/// The paged store speculates: a rejected block is rolled back by
/// rewinding the lease's tables, and the text is the contiguous
/// store's, greedy and sampled, with a draft that is right part of
/// the time and with prompt lookup. Every page comes back.
#[test]
fn a_paged_store_speculates_and_answers_as_a_contiguous_one() {
    // About a KV cache in host memory; Metal attention keeps it on the device.
    let _host = frink_core::weight_matrix::HostScope::new();
    let decoder = small_decoder();
    // One layer of the target's two, with the same seed: right
    // often enough to be accepted, wrong often enough to be cut.
    let draft = crate::server_draft::ServerDraft::from(crate::server_draft::ModelDraft {
        kind: crate::server_draft::DraftKind::Model(frink_models::DraftWeights::new(
            Decoder::new_random_small(test_dense_fixture(), 1, 256),
        )),
        max: 4,
        p_min: 0.0,
    });
    let config = paged_config(&decoder, /* block_size = */ 4, /* blocks = */ 64);
    let free_before = config.store.free_groups();
    let prompt = "abcabcabcabc";
    let run = |params: &GenerationParams,
               paged: Option<&PagedKvConfig>,
               draft: Option<&crate::server_draft::ServerDraft>| {
        let mut text = String::new();
        let (finish, _rows, _ids, usage) = generate(
            &decoder,
            &ServerTokenizer::Byte,
            &StopTokens::default(),
            None,
            prompt,
            params,
            None,
            paged,
            None,
            None,
            draft,
            |_, s| text.push_str(s),
        )
        .expect("generates");
        (text, finish[0].0.clone(), usage)
    };
    let mut sampled = greedy_params(32);
    sampled.sampling.temperature = 0.8;
    sampled.seed = 7;
    let mut cut = false;
    for params in [greedy_params(32), sampled] {
        for d in [Some(&draft), None] {
            let (want, want_finish, want_usage) = run(&params, None, d);
            let (got, got_finish, usage) = run(&params, Some(&config), d);
            assert_eq!(got, want, "the paged store changed the answer");
            assert_eq!(got_finish, want_finish);
            // The same rounds, drafted and accepted alike: the paged
            // store did not decline a block the contiguous one ran.
            assert_eq!(
                (usage.draft_tokens, usage.accepted_draft_tokens),
                (want_usage.draft_tokens, want_usage.accepted_draft_tokens),
            );
            let drafted = usage.draft_tokens.unwrap_or(0);
            let accepted = usage.accepted_draft_tokens.unwrap_or(0);
            cut |= accepted > 0 && drafted > accepted;
        }
    }
    assert!(
        cut,
        "no run both accepted and rejected a draft on the paged store"
    );
    assert_eq!(config.store.free_groups(), free_before, "a page leaked");
}

/// Serving on paged KV must produce the SAME TEXT as serving on
/// contiguous KV.
///
/// This is the property the whole paged path exists to preserve,
/// and the one no lower-level test can state: the decoder tests pin
/// bit-identity of logits, but a caller only ever sees tokens, and
/// between the two sit admission, prefill, the decode loop and
/// sampling. If any of those dispatched differently, the logits
/// could match and the answer still change.
///
/// Greedy sampling makes the comparison exact rather than
/// distributional.
#[test]
fn a_paged_request_generates_the_same_text_as_a_contiguous_one() {
    let decoder = small_decoder();
    let prompt = String::from_utf8(vec![1u8, 2, 3]).unwrap();

    let mut contiguous = String::new();
    let (finish_a, _rows, _ids, usage_a) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &greedy_params(6),
        None,
        None,
        None,
        None,
        None,
        |_, s| contiguous.push_str(s),
    )
    .unwrap();

    let config = paged_config(&decoder, /* block_size = */ 4, /* blocks = */ 64);
    let mut paged = String::new();
    let (finish_b, _rows, _ids, usage_b) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &greedy_params(6),
        None,
        Some(&config),
        None,
        None,
        None,
        |_, s| paged.push_str(s),
    )
    .unwrap();

    assert_eq!(paged, contiguous, "paged serving changed the answer");
    assert_eq!(finish_b, finish_a);
    assert_eq!(usage_b.completion_tokens, usage_a.completion_tokens);
    assert_eq!(usage_b.prompt_tokens, usage_a.prompt_tokens);
}

/// Every page comes back when the request ends.
///
/// `PagedKvCache` has no `Drop`, so releasing is `PagedLease`'s job
/// alone. Without it the store bleeds a whole request's pages per
/// request and a long-running server stops admitting anything, with
/// nothing in the logs to say why. Checked per layer, since the
/// lease releases in a loop and a bound that skipped the last layer
/// would still look right on layer 0.
#[test]
fn a_finished_paged_request_returns_every_page_it_held() {
    let decoder = small_decoder();
    let prompt = String::from_utf8(vec![1u8, 2]).unwrap();
    let config = paged_config(&decoder, 4, 64);
    let before: Vec<usize> = (0..decoder.layers.len())
        .map(|l| config.store.free_blocks(l))
        .collect();

    for _ in 0..3 {
        let mut out = String::new();
        generate(
            &decoder,
            &ServerTokenizer::Byte,
            &StopTokens::default(),
            None,
            &prompt,
            &greedy_params(5),
            None,
            Some(&config),
            None,
            None,
            None,
            |_, s| out.push_str(s),
        )
        .unwrap();
    }

    for (l, expected) in before.iter().enumerate() {
        assert_eq!(
            config.store.free_blocks(l),
            *expected,
            "layer {l} leaked pages across repeated requests"
        );
    }
}

/// **`prompt_logprobs` on the PAGED store, through `generate`.**
///
/// The unit test beside the lease pins that a declining request
/// scores every position; this pins that `generate` DECIDES to
/// decline. With a prefix in the tree and the sharing intent, the
/// request adopts pages it has no rows for, and scoring it would
/// report holes -- which is what the refusal this replaces existed
/// to avoid.
#[test]
fn a_paged_request_scoring_its_prompt_declines_the_prefix_tree() {
    let decoder = small_decoder();
    let block_size = 4;
    let config = paged_config_with_radix(&decoder, block_size, /* blocks = */ 2_000, true);
    let prompt = "abcabcabcabcabcabc";

    let run = |prompt_logprobs: Option<usize>| {
        let mut params = greedy_params(4);
        params.prompt_logprobs = prompt_logprobs;
        let (_finishes, rows, ids, _usage) = generate(
            &decoder,
            &ServerTokenizer::Byte,
            &StopTokens::default(),
            None,
            prompt,
            &params,
            None,
            Some(&config),
            None,
            None,
            None,
            |_, _| {},
        )
        .expect("paged");
        (rows, ids)
    };

    // First request publishes its prefix.
    let (rows, _) = run(None);
    assert!(rows.is_empty(), "a request that did not ask was scored");
    assert!(
        config
            .radix
            .as_ref()
            .expect("configured with a tree")
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .total_size()
            > 0,
        "nothing was published, so declining the tree proves nothing"
    );

    // Second asks to score its prompt: every position, no holes.
    let (rows, ids) = run(Some(3));
    assert_eq!(
        rows.len(),
        ids.len(),
        "one logit row per prompt token, or a position has no score"
    );
    assert!(rows.len() > block_size, "the prompt is shorter than a page");
    assert!(
        rows[0] != rows[rows.len() - 1],
        "every position scored identically, so this proved nothing"
    );
}

/// **`n` > 1 on the PAGED store answers what the contiguous store
/// answers**, and prefills once.
///
/// The end-to-end property the page arithmetic is in service of. A
/// fork that shared the ragged tail page produces plausible text
/// with one choice's token in another's context, which nothing but
/// a comparison against the unforked path can see; and a fork that
/// re-prefilled per choice produces the RIGHT text while billing
/// four prompts for one, which nothing but the usage can see. Both
/// are checked here, because each hides the other's failure.
#[test]
fn several_choices_on_the_paged_store_match_the_contiguous_ones() {
    let decoder = small_decoder();
    let prompt = "abcabcabcabcabcabc";
    let mut four = greedy_params(6);
    // Temperature, not greedy: at temperature 0 every choice is the
    // same sequence by design, and four identical answers cannot
    // show a tail page one choice wrote into another's.
    four.sampling.temperature = 1.0;
    four.n = 4;

    let run = |paged: Option<&PagedKvConfig>, params: &GenerationParams| {
        let mut per_choice = vec![String::new(); 4];
        let (finishes, _rows, _ids, usage) = generate(
            &decoder,
            &ServerTokenizer::Byte,
            &StopTokens::default(),
            None,
            prompt,
            params,
            None,
            paged,
            None,
            None,
            None,
            |choice, s| per_choice[choice].push_str(s),
        )
        .expect("n = 4");
        assert_eq!(finishes.len(), 4, "one finish reason per choice");
        (per_choice, usage)
    };

    let config = paged_config(
        &decoder, /* block_size = */ 4, /* blocks = */ 4_000,
    );
    let (contiguous, contiguous_usage) = run(None, &four);
    let (paged, paged_usage) = run(Some(&config), &four);

    assert_eq!(
        paged, contiguous,
        "the paged forks answered differently from the contiguous ones"
    );
    // The premise, or the comparison above holds trivially.
    assert!(
        contiguous[1..].iter().any(|t| *t != contiguous[0]),
        "every choice matched choice 0, so the derived seeds did nothing: {contiguous:?}"
    );
    // Prefilled ONCE, which is the whole reason the field exists.
    assert_eq!(
        paged_usage.prompt_tokens, contiguous_usage.prompt_tokens,
        "the paged path billed a different number of prompts"
    );

    // **The sensitive half.** At temperature 0 the sampler is
    // deterministic, so every choice MUST be the same sequence: a
    // fork whose pages carry anything but the original's KV shows
    // up here as a choice that differs from choice 0, which the
    // comparison above can miss -- a small logit change crosses a
    // sampling boundary only sometimes, and this one has none to
    // cross.
    let mut greedy = greedy_params(6);
    greedy.n = 4;
    let (greedy_paged, _) = run(Some(&config), &greedy);
    assert!(
        greedy_paged.iter().all(|t| *t == greedy_paged[0]),
        "at temperature 0 the choices must be identical, so a fork read pages that were \
             not the original's: {greedy_paged:?}"
    );
    let (greedy_contiguous, _) = run(None, &greedy);
    assert_eq!(
        greedy_paged[0], greedy_contiguous[0],
        "the paged answer differs from the contiguous one before any fork is involved"
    );
    assert!(!greedy_paged[0].is_empty(), "nothing was generated");
}

/// **A fork predicts exactly what the original predicts.**
///
/// The property every other test here is circumstantial evidence
/// for, stated where it is sharp: feed the same token to the
/// original and to its fork and the logit vectors must be
/// BIT-IDENTICAL, because the two sequences have the same history.
///
/// Text cannot say this. A tiny random decoder's greedy answer
/// survives a zeroed page -- measured, not assumed: with the tail
/// copy removed, four choices still agreed on every token -- so a
/// text comparison is evidence that the plumbing runs and no
/// evidence at all about which bytes it read.
#[test]
fn a_fork_predicts_exactly_what_the_original_predicts() {
    let decoder = small_decoder();
    let block_size = 4;
    let config = paged_config(&decoder, block_size, /* blocks = */ 400);
    // Ragged on purpose: the tail page is the only one a fork
    // copies, so a prompt ending on a boundary cannot see the copy.
    let tokens: Vec<usize> = (1..=9).collect();
    assert_ne!(tokens.len() % block_size, 0, "a ragged tail is the point");
    let max_seq_len = tokens.len() + 8;

    let mut kv = Kv::Paged(
        acquire_paged_caches(
            &decoder,
            &config,
            &tokens,
            max_seq_len,
            PrefixIntent::default(),
        )
        .expect("the store is large enough"),
    );
    let _ = kv.prefill(&decoder, &tokens, false, &|_| ());
    let Kv::Paged(lease) = kv else { unreachable!() };

    let mut fork = Kv::Paged(lease.fork().expect("the store has room"));
    let mut original = Kv::Paged(lease);

    let next = 7usize;
    let pos = tokens.len();
    let want = original.step(&decoder, next, pos);
    let got = fork.step(&decoder, next, pos);

    assert!(
        want.iter().any(|x| *x != 0.0),
        "no logits, so nothing is pinned"
    );
    assert_eq!(
        want, got,
        "the fork predicted something else, so its pages do not carry the original's KV"
    );
}

/// **The fork SHARES the full pages and COPIES only the tail.**
///
/// The whole point of copy-on-write, stated as page arithmetic
/// rather than as text: a fork that copied the prompt would cost
/// one group per prompt page, and a fork that shared everything
/// would put the second choice's tokens in the first's context.
/// The right answer is in between, and only an accounting test can
/// see which one happened -- both wrong versions generate
/// plausible text.
#[test]
fn a_fork_shares_the_full_pages_and_copies_only_the_ragged_tail() {
    let decoder = small_decoder();
    let block_size = 4;
    let config = paged_config(&decoder, block_size, /* blocks = */ 400);
    // Nine positions over pages of four: two full pages and a tail
    // holding one. A prompt that ended on a boundary could not tell
    // a copied tail from a shared one.
    let tokens: Vec<usize> = (1..=9).collect();
    let max_seq_len = tokens.len() + 8;

    // Prefill really writes the positions, so `seq_len` is ragged.
    let mut kv = Kv::Paged(
        acquire_paged_caches(
            &decoder,
            &config,
            &tokens,
            max_seq_len,
            PrefixIntent::default(),
        )
        .expect("the store is large enough"),
    );
    let _ = kv.prefill(&decoder, &tokens, false, &|_| ());
    let Kv::Paged(lease) = kv else { unreachable!() };
    assert_eq!(
        lease.caches[0].seq_len(),
        tokens.len(),
        "prefill did not run"
    );

    let held = lease.groups.len();
    let free_before = config.store.free_groups();
    let fork = lease.fork().expect("the store has room");

    // Every page but the shared prefix is fresh, and the shared
    // prefix cost nothing.
    let shared = tokens.len() / block_size;
    assert_eq!(
        free_before - config.store.free_groups(),
        held - shared,
        "the fork took the wrong number of pages: it should share {shared} full pages \
             of {held} and take the rest"
    );
    assert!(shared > 0, "no page was shared, so this proved nothing");

    // The shared ones are the SAME groups, with two holders each.
    for i in 0..shared {
        assert_eq!(
            lease.groups[i], fork.groups[i],
            "page {i} was copied where it should have been shared"
        );
        assert_eq!(
            config.store.group_refs(lease.groups[i].unwrap()),
            2,
            "shared page {i} has the wrong holder count"
        );
    }
    // The tail is NOT, or the two choices write into one page.
    assert_ne!(
        lease.groups[shared], fork.groups[shared],
        "the part-written tail page was shared, so the second choice's token would \
             land in the first choice's context"
    );
}

/// **The copied tail carries the original's CONTENT.**
///
/// A fork that allocated a fresh tail page and forgot to copy it
/// would pass the accounting test above exactly -- same page
/// counts, same sharing -- and answer from zeroed keys for the
/// positions inside that page. So the bytes are compared directly.
#[test]
fn the_copied_tail_page_holds_the_same_keys_as_the_original() {
    let decoder = small_decoder();
    let block_size = 4;
    let config = paged_config(&decoder, block_size, /* blocks = */ 400);
    let tokens: Vec<usize> = (1..=9).collect();
    let max_seq_len = tokens.len() + 8;

    let mut kv = Kv::Paged(
        acquire_paged_caches(
            &decoder,
            &config,
            &tokens,
            max_seq_len,
            PrefixIntent::default(),
        )
        .expect("the store is large enough"),
    );
    let _ = kv.prefill(&decoder, &tokens, false, &|_| ());
    let Kv::Paged(lease) = kv else { unreachable!() };

    let fork = lease.fork().expect("the store has room");
    let tail = tokens.len() / block_size;
    let (src, dst) = (lease.groups[tail].unwrap(), fork.groups[tail].unwrap());
    assert_ne!(src, dst, "the tail was shared, so this proved nothing");

    let a = config.store.group_blocks(src);
    let b = config.store.group_blocks(dst);
    let mut compared = 0usize;
    for layer in 0..a.len() {
        let store = config.store.read(layer);
        // Only the written offsets: the rest of the page is
        // whatever it was, and a copy of it is not load-bearing.
        for offset in 0..tokens.len() % block_size {
            assert_eq!(
                store.k_row(a[layer], offset),
                store.k_row(b[layer], offset),
                "layer {layer} offset {offset}: the fork's tail page was not copied"
            );
            assert_eq!(store.v_row(a[layer], offset), store.v_row(b[layer], offset),);
            compared += 1;
        }
    }
    assert!(compared > 0, "nothing was compared");
    // And the rows really carry something, or two zeroed pages
    // would compare equal and prove nothing.
    let store = config.store.read(0);
    assert!(
        store.k_row(a[0], 0).to_f32_vec().iter().any(|x| *x != 0.0),
        "the original's tail page is all zeros, so equality proves nothing"
    );
}

/// A fork releases its pages when it drops, like every other lease.
///
/// The failure this catches is the expensive one: a fork that held
/// the shared prefix without retaining it would let the ORIGINAL's
/// drop free pages the fork still reads, and a fork that retained
/// without releasing would leak the whole prompt once per choice.
#[test]
fn forks_return_every_page_they_took_and_no_more() {
    let decoder = small_decoder();
    let block_size = 4;
    let config = paged_config(&decoder, block_size, /* blocks = */ 400);
    let tokens: Vec<usize> = (1..=9).collect();
    let max_seq_len = tokens.len() + 8;
    let free_at_rest = config.store.free_groups();

    {
        let mut kv = Kv::Paged(
            acquire_paged_caches(
                &decoder,
                &config,
                &tokens,
                max_seq_len,
                PrefixIntent::default(),
            )
            .unwrap(),
        );
        let _ = kv.prefill(&decoder, &tokens, false, &|_| ());
        let Kv::Paged(lease) = kv else { unreachable!() };
        let forks: Vec<PagedLease> = (0..3).map(|_| lease.fork().expect("room")).collect();
        assert_eq!(forks.len(), 3);
        assert_eq!(
            config.store.group_refs(lease.groups[0].unwrap()),
            4,
            "one original and three forks should hold the first page"
        );
    }

    assert_eq!(
        config.store.free_groups(),
        free_at_rest,
        "a fork leaked pages, or released one it did not hold"
    );
}

/// A windowed request refuses to fork BY NAME rather than forking
/// into two sequences that recycle out of one set of pages.
#[test]
fn a_sliding_window_request_refuses_to_fork() {
    let decoder = windowed_decoder(8);
    let config = paged_config(&decoder, 4, /* blocks = */ 200);
    let tokens: Vec<usize> = vec![1, 2, 3];
    let lease = acquire_paged_caches(
        &decoder,
        &config,
        &tokens,
        tokens.len() + 64,
        PrefixIntent::default(),
    )
    .expect("the store is large enough");
    assert!(
        lease.window.is_some(),
        "not a windowed request, so this proved nothing"
    );
    assert_eq!(lease.fork().err(), Some(ForkRefused::SlidingWindow));
}

/// A store with no room refuses in the caller's hand and gives back
/// what the attempt took.
///
/// The half that matters is the second: a fork that ran out on its
/// last page and returned early would strand every page it had
/// already taken, and the server would lose them until it restarted.
#[test]
fn a_fork_that_cannot_be_taken_returns_the_pages_it_took() {
    let decoder = small_decoder();
    let block_size = 4;
    let tokens: Vec<usize> = (1..=9).collect();
    let max_seq_len = tokens.len() + 40;
    // Exactly one request's worth, so the first fork cannot be
    // taken and must try, take some, and give them back.
    let need = {
        let sized = paged_config(&decoder, block_size, 1_000);
        let lease = acquire_paged_caches(
            &decoder,
            &sized,
            &tokens,
            max_seq_len,
            PrefixIntent::default(),
        )
        .unwrap();
        lease.groups.len()
    };
    let config = paged_config(&decoder, block_size, need);
    let mut kv = Kv::Paged(
        acquire_paged_caches(
            &decoder,
            &config,
            &tokens,
            max_seq_len,
            PrefixIntent::default(),
        )
        .expect("sized to exactly one request"),
    );
    let _ = kv.prefill(&decoder, &tokens, false, &|_| ());
    let Kv::Paged(lease) = kv else { unreachable!() };

    assert_eq!(config.store.free_groups(), 0, "the store should be full");
    assert_eq!(lease.fork().err(), Some(ForkRefused::StoreExhausted));
    assert_eq!(
        config.store.free_groups(),
        0,
        "the failed fork should have given back exactly what it took"
    );
    // And the original is untouched: it still holds every page.
    assert_eq!(lease.groups.len(), need);
}
