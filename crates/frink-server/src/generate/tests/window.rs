//! A sliding window over the paged store.

use super::*;

/// The arithmetic both admission paths share, on its own.
///
/// A unit test because the two callers price the same request in
/// different units -- the store in page groups, the batch
/// scheduler's budget in positions -- and a formula that drifted
/// between them would have the two components refusing and
/// admitting the same request.
#[test]
fn a_window_prices_a_request_at_its_prompt_plus_a_bound() {
    let block_size = 4;
    let policy = WindowPolicy::new(8, block_size);
    let bound = slide_hold_bound(8, &policy);
    assert_eq!(bound, 2 * (8 + SWA_RETAIN_GAP) + 128 + 2 * block_size);

    // Full attention: the whole sequence, however long.
    assert_eq!(paged_hold_positions(10_000, 3, block_size, None), 10_000);
    assert_eq!(paged_groups_needed(10_000, 3, block_size, None), 2_500);

    // Windowed: prompt plus the bound plus a page of slack, and
    // flat in `max_seq_len` -- ten times the generation costs the
    // same pages, which IS the feature.
    let held = paged_hold_positions(10_000, 3, block_size, Some(&policy));
    assert_eq!(held, 3 + bound + block_size);
    assert_eq!(
        paged_hold_positions(100_000, 3, block_size, Some(&policy)),
        held,
        "a longer generation must not cost more pages"
    );
    // But a longer PROMPT does, because prefill materialises
    // positions 0..prompt_len to reuse the one prefill kernel.
    assert!(paged_hold_positions(10_000, 900, block_size, Some(&policy)) > held);

    // And a request shorter than the bound is not made more
    // expensive by being windowed.
    assert_eq!(paged_hold_positions(20, 3, block_size, Some(&policy)), 20);
    assert_eq!(
        paged_groups_needed(20, 3, block_size, Some(&policy)),
        paged_groups_needed(20, 3, block_size, None)
    );
}

/// THE ACCEPTANCE PROPERTY of this feature: a window model holds its
/// prompt and a window, not its whole context.
///
/// Stated as the only thing an operator can actually observe --
/// whether the request is served. One store, one prompt, one length,
/// two models: the windowed one runs, the full-attention one is
/// refused by the same store. The window is the whole difference.
#[test]
fn a_window_model_runs_on_a_store_too_small_for_its_whole_context() {
    let window = 8;
    let windowed = windowed_decoder(window);
    assert_eq!(
        windowed.config.uniform_sliding_window(),
        Some(window),
        "the fixture must be uniformly windowed or this test proves nothing"
    );
    let full = small_decoder();
    assert_eq!(full.config.uniform_sliding_window(), None);

    let block_size = 4;
    let prompt = String::from_utf8(vec![1u8, 2, 3]).unwrap();
    let max_tokens = 400;
    // Between the two answers: 48 groups for the windowed request,
    // 101 for the same request without a window.
    let blocks = 60;
    let params = run_to_completion(max_tokens);

    let win_config = paged_config(&windowed, block_size, blocks);
    let mut out = String::new();
    let (_, _rows, _ids, usage) = generate(
        &windowed,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &params,
        None,
        Some(&win_config),
        None,
        None,
        None,
        |_, s| out.push_str(s),
    )
    .expect("a window model must fit a store sized for its window");
    assert_eq!(usage.completion_tokens, max_tokens);

    // Full attention, and ALTERNATING attention, are both refused by
    // the same store. The alternating case is the one worth spelling
    // out: its `kv_block_window` is `Some(8)`, so a slide keyed on
    // that question would have admitted it and then freed pages its
    // full-attention layers were still reading -- a wrong answer
    // rather than a refusal.
    let mut alternating_cfg = test_dense_fixture();
    alternating_cfg.sliding_window = Some(window);
    alternating_cfg.swa_layers = frink_models::swa_layers::SwaLayers::period(2, false);
    let alternating = Decoder::new_random_small(alternating_cfg, 2, 256);
    assert_eq!(alternating.config.kv_block_window(), Some(window));
    assert_eq!(alternating.config.uniform_sliding_window(), None);

    for (name, model) in [("full attention", &full), ("alternating", &alternating)] {
        let config = paged_config(model, block_size, blocks);
        let err = generate(
            model,
            &ServerTokenizer::Byte,
            &StopTokens::default(),
            None,
            &prompt,
            &params,
            None,
            Some(&config),
            None,
            None,
            None,
            |_, _| {},
        )
        .unwrap_err();
        let refused = matches!(err, DecodeError::KvBudgetExceeded { .. });
        assert!(refused, "{name}: {err}");
    }
}

/// Sliding must not change what the model says.
///
/// The sharp end of the whole design: a recycled page is overwritten
/// by a later position, so a page freed one token too early does not
/// fail -- it answers with another position's keys. Greedy sampling
/// against the contiguous path, which applies the same window in
/// attention and frees nothing, makes that visible as different
/// text.
///
/// Long enough to slide many times over: the default cadence is 128
/// steps, so a six-token test would exercise none of this.
#[test]
fn a_sliding_paged_request_says_the_same_thing_as_a_contiguous_one() {
    let decoder = windowed_decoder(8);
    let prompt = String::from_utf8(vec![1u8, 2, 3]).unwrap();
    let params = run_to_completion(400);

    let mut contiguous = String::new();
    generate(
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
        |_, s| contiguous.push_str(s),
    )
    .unwrap();

    let config = paged_config(&decoder, /* block_size = */ 4, /* blocks = */ 60);
    let mut paged = String::new();
    generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &params,
        None,
        Some(&config),
        None,
        None,
        None,
        |_, s| paged.push_str(s),
    )
    .unwrap();

    assert_eq!(paged, contiguous, "the window slide changed the answer");
}

/// Once the window is sliding, a request stops asking the store for
/// pages: it reuses its own.
///
/// This is what keeps the footprint flat, and it is measured as the
/// STORE's free-group count rather than as anything the lease
/// reports about itself. A request that quietly kept acquiring would
/// still answer correctly and would still bring a busy server down.
#[test]
fn a_long_windowed_generation_stops_taking_pages_from_the_store() {
    let decoder = windowed_decoder(8);
    let block_size = 4;
    let config = paged_config(&decoder, block_size, /* blocks = */ 200);
    let tokens: Vec<usize> = vec![1, 2, 3];

    let mut lease = acquire_paged_caches(
        &decoder,
        &config,
        &tokens,
        tokens.len() + 4_000,
        PrefixIntent::default(),
    )
    .expect("the store holds a window's worth");
    let after_admission = config.store.free_groups();
    let held = lease.groups.len();

    for pos in tokens.len()..tokens.len() + 4_000 {
        lease.before_step(pos);
        assert_eq!(
            config.store.free_groups(),
            after_admission,
            "position {pos} took a page from the store instead of recycling"
        );
    }
    assert!(
        lease.window.as_ref().unwrap().released > 0,
        "4000 positions at a window of 8 must have slid"
    );
    // Live pages plus spares is what admission reserved: recycling
    // moves groups between the two, it does not create or lose them.
    assert_eq!(
        lease.groups.iter().flatten().count() + lease.spare.len(),
        held
    );
}

/// A tool call holds the window back at the position the next turn
/// will rejoin at.
///
/// An agentic turn does not end the conversation: the harness runs
/// the tool and comes back with the same context up to the call and
/// a different one after it. So the position where the call opened
/// is where the next request rejoins, and a window that followed the
/// cursor would have thrown it away by then.
///
/// Two identical runs, one with the checkpoint's anchor token
/// configured and one without, differing only in that. The anchored
/// one must hold strictly more, and must then let go once the cursor
/// has drifted a whole window past -- because holding the cursor and
/// an unbounded-distance anchor is what the pool sizing cannot pay
/// for.
#[test]
fn a_tool_call_anchor_holds_the_window_back_and_then_lets_go() {
    let anchor_token = 77;
    let block_size = 4;
    let decoder = windowed_decoder(8);
    let tokens: Vec<usize> = vec![1, 2, 3];

    // Released positions at `check`, with the anchor token offered
    // at each of `at`, when `armed`.
    let released_at = |armed: bool, at: &[usize], check: usize| -> usize {
        let mut config = paged_config(&decoder, block_size, 400);
        // Every four steps rather than every 128: the cadence is
        // what makes the anchor's effect observable at a chosen
        // position rather than at the next multiple of the default.
        config.slide_interval = 4;
        config.anchor_token = armed.then_some(anchor_token as u32);
        let mut lease = acquire_paged_caches(
            &decoder,
            &config,
            &tokens,
            tokens.len() + 1_000,
            PrefixIntent::default(),
        )
        .expect("the store is large enough");
        for pos in tokens.len()..check {
            if at.contains(&(pos + 1)) {
                lease.observe_sampled(anchor_token, pos + 1, false);
            }
            lease.before_step(pos);
        }
        lease.window.as_ref().unwrap().released
    };

    // Just after the call: the anchored run has held on to the
    // pages around it, the unanchored one has moved past them.
    let first = 200;
    assert!(
        released_at(true, &[first], 208) < released_at(false, &[first], 208),
        "the anchor did not hold the window back"
    );

    // Far past it: the anchored run has caught up, because the turn
    // is clearly not about to end and holding two windows an
    // unbounded distance apart needs an unbounded pool.
    assert_eq!(
        released_at(true, &[first], 600),
        released_at(false, &[first], 600),
        "the anchor was never dropped, so the hold is unbounded"
    );

    // And a LATER call anchors again. Only the first call of a turn
    // is the anchor, so a request that had one and dropped it must
    // be able to take another -- otherwise one early tool call
    // spends the anchor for the whole rest of the conversation.
    let second = 600;
    assert!(
        released_at(true, &[first, second], 610) < released_at(false, &[], 610),
        "a dropped anchor left the request unable to take another"
    );
}

/// A slid request returns its recycled pages too.
///
/// `Drop` releases what `groups` names, and a slide takes groups OUT
/// of `groups` -- so a lease that forgot its spare list would give
/// back only the live window and leak everything the slide had
/// recycled, which on a window model is most of what it held.
/// Checked per layer, since a bound that skipped the last layer
/// would still look right on layer 0.
#[test]
fn a_slid_request_returns_the_pages_it_recycled_as_well_as_the_ones_it_held() {
    let decoder = windowed_decoder(8);
    let prompt = String::from_utf8(vec![1u8, 2, 3]).unwrap();
    let config = paged_config(&decoder, /* block_size = */ 4, /* blocks = */ 60);
    let before: Vec<usize> = (0..decoder.layers.len())
        .map(|l| config.store.free_blocks(l))
        .collect();

    // Three runs on a store that could not serve even one of them
    // twice over: a leak shows as the second run being refused.
    for run in 0..3 {
        let mut out = String::new();
        generate(
            &decoder,
            &ServerTokenizer::Byte,
            &StopTokens::default(),
            None,
            &prompt,
            &run_to_completion(400),
            None,
            Some(&config),
            None,
            None,
            None,
            |_, s| out.push_str(s),
        )
        .unwrap_or_else(|e| panic!("run {run} was refused: {e}"));
    }

    for (l, expected) in before.iter().enumerate() {
        assert_eq!(
            config.store.free_blocks(l),
            *expected,
            "layer {l} kept the pages a slid request recycled"
        );
    }
}

/// THE SAFETY BOUNDARY: every page the kernel still reads is one the
/// lease still owns.
///
/// The paged attention kernel indexes `block_table[t / block_size]`
/// for `t` from `seq_len - window`, so an index in that range whose
/// group has been recycled is a page some LATER position has been
/// writing into. That does not fail -- it answers with another
/// position's keys.
///
/// Checked as a property at every step rather than at the end,
/// because a page freed one step too early is back to being safe a
/// few steps later once the window has moved past it. And checked
/// here rather than through generated text, which cannot see it: the
/// reserve slack means a recycled page is not physically reused
/// until long after the window has left it, so a slide freeing a
/// whole window too much still produces the right answer on this
/// fixture. Robust, but not evidence -- so the invariant is stated
/// where it is true rather than where it happens to show.
#[test]
fn every_page_the_kernel_still_reads_is_one_the_lease_still_owns() {
    let window = 8;
    let block_size = 4;
    let decoder = windowed_decoder(window);
    let config = paged_config(&decoder, block_size, /* blocks = */ 200);
    let tokens: Vec<usize> = vec![1, 2, 3];

    let mut lease = acquire_paged_caches(
        &decoder,
        &config,
        &tokens,
        tokens.len() + 4_000,
        PrefixIntent::default(),
    )
    .expect("the store holds a window's worth");

    for pos in tokens.len()..tokens.len() + 4_000 {
        lease.before_step(pos);
        // What attention sees once this position is written.
        let seq_len = pos + 1;
        let first = seq_len.saturating_sub(window) / block_size;
        for (i, group) in lease.groups[first..=pos / block_size].iter().enumerate() {
            let page = first + i;
            assert!(
                group.is_some(),
                "at position {pos} the window reaches page {page}, which was recycled"
            );
        }
    }
    assert!(
        lease.window.as_ref().unwrap().released > 0,
        "nothing was recycled, so this proved nothing"
    );
}

/// A slid request never gives away the prefix the tree owns.
///
/// Those pages are shared: another request is attending over them
/// right now, and a third will adopt them tomorrow. The slide floors
/// at the locked prefix rather than at zero for exactly that reason,
/// and this checks the floor by looking at which page groups are
/// still there rather than at what the policy returned.
#[test]
fn a_slid_request_never_recycles_the_prefix_the_tree_owns() {
    let decoder = windowed_decoder(8);
    let block_size = 4;
    let config = paged_config_with_radix(&decoder, block_size, 400, true);

    // Publish a prefix: a short request, which does not slide, so
    // its pages reach the tree.
    let shared: Vec<u8> = (1u8..=16).collect();
    let prompt = String::from_utf8(shared.clone()).unwrap();
    generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &greedy_params(2),
        None,
        Some(&config),
        None,
        None,
        None,
        |_, _| {},
    )
    .unwrap();

    // A second request off that prefix, driven long past the window.
    let tokens: Vec<usize> = shared.iter().map(|&b| b as usize).collect();
    let mut lease = acquire_paged_caches(
        &decoder,
        &config,
        &tokens,
        tokens.len() + 3_000,
        PrefixIntent::default(),
    )
    .expect("the store is large enough");
    let locked = lease.adopted_positions(block_size);
    assert!(locked > 0, "this test needs a real prefix match");

    for pos in tokens.len()..tokens.len() + 3_000 {
        lease.before_step(pos);
    }
    let released = lease.window.as_ref().unwrap().released;
    assert!(released >= locked, "the slide must have passed the prefix");
    for (i, group) in lease.groups[..locked / block_size].iter().enumerate() {
        assert!(
            group.is_some(),
            "page {i} of the shared prefix was recycled out from under the tree"
        );
    }
}

/// A sequence whose window slid is NOT published to the tree.
///
/// The tree keys on a prefix, and a slid sequence's prefix is
/// precisely the part it gave away -- what it still holds is a
/// suffix at the cursor. Publishing anyway would hand the next
/// request pages whose contents belong a thousand positions later,
/// and it would match on them, and the answer would be wrong rather
/// than slow.
///
/// The control is the same prompt on a request too short to slide,
/// which does publish. Without it this test would pass against a
/// tree that never publishes anything.
#[test]
fn a_slid_sequence_is_not_published_to_the_tree() {
    let decoder = windowed_decoder(8);
    let block_size = 4;
    let prompt = String::from_utf8((1u8..=16).collect::<Vec<u8>>()).unwrap();

    let cached_after = |first: GenerationParams| -> usize {
        let config = paged_config_with_radix(&decoder, block_size, 400, true);
        let mut out = String::new();
        generate(
            &decoder,
            &ServerTokenizer::Byte,
            &StopTokens::default(),
            None,
            &prompt,
            &first,
            None,
            Some(&config),
            None,
            None,
            None,
            |_, s| out.push_str(s),
        )
        .unwrap();
        // What the SECOND request adopted, which on a fresh tree is
        // only ever what the first published.
        let mut probe = String::new();
        let (_, _rows, _ids, usage) = generate(
            &decoder,
            &ServerTokenizer::Byte,
            &StopTokens::default(),
            None,
            &prompt,
            &greedy_params(2),
            None,
            Some(&config),
            None,
            None,
            None,
            |_, s| probe.push_str(s),
        )
        .unwrap();
        usage.cached_tokens.unwrap_or(0)
    };

    assert!(
        cached_after(greedy_params(2)) > 0,
        "a request that never slid must publish its pages"
    );
    assert_eq!(
        cached_after(run_to_completion(600)),
        0,
        "a slid sequence published a prefix it no longer holds"
    );
}
