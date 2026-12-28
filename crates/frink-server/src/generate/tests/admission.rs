//! What a request may take before it starts: pages, blocks, context.

use super::*;

/// THE ACCEPTANCE PROPERTY: two prompts sharing a prefix hold ONE
/// copy of its pages, not two.
///
/// This is what `frink-models::prefix_cache` structurally cannot
/// do. That one clones a `Vec<KvCache>` per entry, so the second
/// conversation off a shared system prompt holds its own copy of
/// that prompt's KV. Here the second adopts the first's page
/// groups and the refcount goes to two, so the pages consumed by
/// two requests are strictly fewer than twice one request's.
///
/// Measured as free groups, which is the store's own count rather
/// than a number this test computes.
#[test]
fn two_prompts_sharing_a_prefix_hold_one_copy_of_it() {
    let decoder = small_decoder();
    // A shared prefix of 8 bytes, then one differing byte each.
    let shared: Vec<u8> = (1u8..=8).collect();
    let mut a = shared.clone();
    a.push(40);
    let mut b = shared.clone();
    b.push(50);
    let prompt_a = String::from_utf8(a).unwrap();
    let prompt_b = String::from_utf8(b).unwrap();

    let run = |config: &PagedKvConfig, prompt: &str| -> String {
        let mut out = String::new();
        generate(
            &decoder,
            &ServerTokenizer::Byte,
            &StopTokens::default(),
            None,
            prompt,
            &greedy_params(2),
            None,
            Some(config),
            None,
            None,
            None,
            |_, s| out.push_str(s),
        )
        .unwrap();
        out
    };

    // Measured as what each request COSTS the store, not what is
    // free afterwards: without a tree every group is released at
    // the end, so free-afterwards is identical either way and
    // measures nothing. With a tree, pages it keeps stay held, so
    // the drop in free groups is what each request added.
    let cfg = paged_config_with_radix(&decoder, 4, 64, true);
    let start = cfg.store.free_groups();
    let text_a = run(&cfg, &prompt_a);
    let after_a = cfg.store.free_groups();
    let text_b = run(&cfg, &prompt_b);
    let after_b = cfg.store.free_groups();

    let cost_a = start - after_a;
    let cost_b = after_a - after_b;
    assert!(cost_a > 0, "the first request must publish something");
    assert!(
        cost_b < cost_a,
        "the second request shares A's prefix and must cost less \
             (first {cost_a} groups, second {cost_b})"
    );

    // And the saving is REPORTED, not merely real: a caller sees
    // the adopted positions as `cached_tokens`, the same field the
    // contiguous prefix cache uses for the same meaning.
    let cfg2 = paged_config_with_radix(&decoder, 4, 64, true);
    let mut sink = String::new();
    let (_f, _rows, _ids, first_usage) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt_a,
        &greedy_params(2),
        None,
        Some(&cfg2),
        None,
        None,
        None,
        |_, s| sink.push_str(s),
    )
    .unwrap();
    assert_eq!(
        first_usage.cached_tokens,
        Some(0),
        "a cold tree reuses nothing"
    );
    let (_f, _rows, _ids, second_usage) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt_b,
        &greedy_params(2),
        None,
        Some(&cfg2),
        None,
        None,
        None,
        |_, s| sink.push_str(s),
    )
    .unwrap();
    let reused = second_usage.cached_tokens.expect("a tree is configured");
    assert!(
        reused >= 8,
        "the 8-token shared prefix must be reported as reused, got {reused}"
    );

    // And the answers are unchanged: adopting a prefix must not
    // change what the model says. A cache that is fast and wrong is
    // worse than no cache.
    let plain = paged_config(&decoder, 4, 64);
    assert_eq!(text_a, run(&plain, &prompt_a), "prompt A changed");
    assert_eq!(text_b, run(&plain, &prompt_b), "prompt B changed");
}

/// Repeated requests off one prefix do not exhaust the store.
///
/// The leak this guards is specific: `insert_prefix` reports how
/// much of the span the tree ALREADY had, and those pages of ours
/// are the ones the tree did not take. Retaining the wrong range
/// either leaks them (retained but never released) or frees pages
/// the tree still points at.
#[test]
fn many_requests_off_one_prefix_neither_leak_nor_free_the_trees_pages() {
    let decoder = small_decoder();
    let config = paged_config_with_radix(&decoder, 4, 64, true);
    let shared: Vec<u8> = (1u8..=8).collect();

    let mut lows = Vec::new();
    for suffix in 0..6u8 {
        let mut p = shared.clone();
        p.push(60 + suffix);
        let prompt = String::from_utf8(p).unwrap();
        let mut out = String::new();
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
            |_, s| out.push_str(s),
        )
        .expect("the store is sized for many of these");
        lows.push(config.store.free_groups());
    }

    // The tree keeps some pages forever, so free groups settle to a
    // floor rather than returning to the start. What must NOT
    // happen is a monotone slide toward zero: after the prefix is
    // published once, later requests off it cost only their own
    // suffix, so the last two runs must leave the same amount free.
    assert_eq!(
        lows[lows.len() - 1],
        lows[lows.len() - 2],
        "steady state expected once the shared prefix is published; \
             free groups per run were {lows:?}"
    );
    assert!(
        lows[lows.len() - 1] > 0,
        "the store must not have been consumed: {lows:?}"
    );
}

/// A request too big for the store is refused at admission, having
/// emitted nothing and taken no page.
///
/// The refusal must happen BEFORE any work: `sample_until_stop`
/// takes a closure returning `Vec<f32>` with nowhere to report a
/// store that ran dry at token 300 of 400, which is why
/// `acquire_paged_caches` reserves the whole worst-case length up
/// front. The same reasoning `acquire_pooled_caches` records having
/// learned from a live panic.
#[test]
fn a_paged_request_too_big_for_the_store_is_refused_before_emitting_anything() {
    let decoder = small_decoder();
    let prompt = String::from_utf8(vec![1u8, 2, 3, 4]).unwrap();
    // One block of 2 positions per layer against a prompt of 4 plus
    // 8 more tokens.
    let config = paged_config(&decoder, /* block_size = */ 2, /* blocks = */ 1);

    let result = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &greedy_params(8),
        None,
        Some(&config),
        None,
        None,
        None,
        |_, _| panic!("a refused request must not emit"),
    );
    assert!(
        matches!(result, Err(DecodeError::KvBudgetExceeded { .. })),
        "expected a typed refusal, got {result:?}"
    );
    for l in 0..decoder.layers.len() {
        assert_eq!(
            config.store.free_blocks(l),
            1,
            "layer {l} must keep every page after a refusal"
        );
    }
}

#[test]
fn generate_succeeds_with_a_pool_that_has_enough_blocks() {
    let decoder = small_decoder(); // 2 layers
    let prompt = String::from_utf8(vec![1u8, 2]).unwrap();
    let pool = Arc::new(Mutex::new(KvBlockPool::new(64, 2)));
    let config = pool_config(pool.clone(), Duration::ZERO);

    let mut out = String::new();
    let (finish, _rows, _ids, _usage) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &greedy_params(5),
        Some(&config),
        None,
        None,
        None,
        None,
        |_, s| out.push_str(s),
    )
    .unwrap();
    assert_eq!(finish[0].0, FinishReason::Length);
    assert_eq!(
        pool.lock().unwrap().free_blocks(),
        2,
        "every acquired block must be released once the request finishes"
    );
}

/// Regression test for a real bug caught by live testing (not by
/// any unit test): with a small `block_size`, a request whose
/// prompt + max_tokens exceeds one block used to reserve only one
/// block per layer at admission time, then panic deep inside
/// `Decoder::forward_token` once decode outgrew that block and the
/// pool had nothing left to grow into (`KvCache::push` returning
/// `Err` where `forward_token` assumes it can't fail). Fixed by
/// having `acquire_pooled_caches` reserve blocks for the whole
/// worst-case sequence length up front. This test must not panic --
/// it must either succeed cleanly or fail at admission with
/// `KvPoolExhausted`, never partway through decode.
#[test]
fn generate_reserves_enough_blocks_up_front_for_a_sequence_spanning_multiple_blocks() {
    let decoder = small_decoder(); // 2 layers
    let prompt = String::from_utf8(vec![1u8, 2]).unwrap(); // 2 tokens via ByteTokenizer
    let max_tokens = 10;
    let block_size = 2;
    // prompt (2) + max_tokens (10) = 12 positions -> 6 blocks/layer * 2 layers = 12 blocks.
    let pool = Arc::new(Mutex::new(KvBlockPool::new(block_size, 12)));
    let config = pool_config(pool.clone(), Duration::ZERO);

    let (finish, _rows, _ids, _usage) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &greedy_params(max_tokens),
        Some(&config),
        None,
        None,
        None,
        None,
        |_, _| {},
    )
    .unwrap();
    assert_eq!(finish[0].0, FinishReason::Length);
    assert_eq!(pool.lock().unwrap().free_blocks(), 12);
}

/// One block short of the worst case means the pool can *never*
/// serve this request, so the refusal is the immovable one -- a 400
/// naming `device_memory_budget_exceeded`, not a 503 inviting a
/// retry that an empty pool would refuse identically.
///
/// Confirmed to FAIL when `pool_immovable_refusal` is removed from
/// `generate` (the request falls through to the acquisition and
/// comes back as the retryable `KvPoolExhausted`), and when its
/// `needed <= total_blocks` comparison is loosened to `<`.
#[test]
fn generate_fails_at_admission_not_mid_decode_when_the_pool_cannot_cover_the_worst_case() {
    let decoder = small_decoder(); // 2 layers
    let prompt = String::from_utf8(vec![1u8, 2]).unwrap();
    let max_tokens = 10;
    let block_size = 2;
    // One block short of the 12 the worst case (see the test
    // above) actually needs.
    let pool = Arc::new(Mutex::new(KvBlockPool::new(block_size, 11)));
    let config = pool_config(pool.clone(), Duration::ZERO);

    let result = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &greedy_params(max_tokens),
        Some(&config),
        None,
        None,
        None,
        None,
        |_, _| {},
    );
    let err = result.expect_err("11 blocks cannot cover a 12-block worst case");
    assert!(
        matches!(
            &err,
            DecodeError::KvBudgetExceeded { binding, positions, .. }
                if *binding == frink_models::Ceiling::DeviceMemory.code()
                    && *positions == 12
        ),
        "expected an immovable device-memory refusal, got {err:?}"
    );
    assert_eq!(
        err.retry_after_secs(),
        None,
        "no wait frees blocks that do not exist"
    );
    assert_eq!(
        pool.lock().unwrap().free_blocks(),
        11,
        "a rejected request must leave the pool exactly as it found it"
    );
}

/// A one-block pool cannot hold a two-layer model's caches under any
/// schedule, so this is the immovable refusal too.
#[test]
fn generate_rejects_the_request_without_leaking_blocks_when_the_pool_is_too_small() {
    let decoder = small_decoder(); // 2 layers -> needs 2 blocks, one per layer's cache
    let prompt = String::from_utf8(vec![1u8, 2]).unwrap();
    let pool = Arc::new(Mutex::new(KvBlockPool::new(64, 1)));
    let config = pool_config(pool.clone(), Duration::ZERO);

    let result = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &greedy_params(5),
        Some(&config),
        None,
        None,
        None,
        None,
        |_, _| {},
    );
    let err = result.expect_err("one block cannot hold two layers' caches");
    assert!(
        matches!(
            &err,
            DecodeError::KvBudgetExceeded { binding, .. }
                if *binding == frink_models::Ceiling::DeviceMemory.code()
        ),
        "expected an immovable device-memory refusal, got {err:?}"
    );
    assert_eq!(
        pool.lock().unwrap().free_blocks(),
        1,
        "a rejected request must leave the pool exactly as it found it"
    );
}

#[test]
fn generate_releases_blocks_so_back_to_back_requests_do_not_starve_the_pool() {
    let decoder = small_decoder(); // 2 layers
    let prompt = String::from_utf8(vec![1u8, 2]).unwrap();
    // Just enough for one request's caches at a time -- a second,
    // concurrent request would be rejected, but a *sequential*
    // second request must succeed once the first has returned its
    // blocks.
    let pool = Arc::new(Mutex::new(KvBlockPool::new(64, 2)));
    let config = pool_config(pool.clone(), Duration::ZERO);

    for _ in 0..3 {
        let (finish, _rows, _ids, _usage) = generate(
            &decoder,
            &ServerTokenizer::Byte,
            &StopTokens::default(),
            None,
            &prompt,
            &greedy_params(5),
            Some(&config),
            None,
            None,
            None,
            None,
            |_, _| {},
        )
        .unwrap();
        assert_eq!(finish[0].0, FinishReason::Length);
    }
    assert_eq!(pool.lock().unwrap().free_blocks(), 2);
}

/// `queue_wait = 0` must reject on the first failed attempt rather
/// than retry.
///
/// The pool here is big enough for the request and *momentarily*
/// held by someone else, which is the only situation in which
/// `KvPoolExhausted` is an honest answer: a pool permanently too
/// small is refused earlier, by `pool_immovable_refusal`, and would
/// make the timing assertion below vacuous.
#[test]
fn generate_with_zero_queue_wait_rejects_immediately() {
    let decoder = small_decoder(); // 2 layers -> needs 2 blocks
    let prompt = String::from_utf8(vec![1u8, 2]).unwrap();
    let pool = Arc::new(Mutex::new(KvBlockPool::new(64, 2)));

    // Another in-flight request holding both blocks for longer than
    // this request is willing to wait for them.
    let holder_pool = pool.clone();
    let holder = std::thread::spawn(move || {
        let mut held = KvCache::with_pool(1, 1, holder_pool, 0).unwrap();
        held.push(&[0.0], &[0.0]).unwrap(); // crosses into the second block
        std::thread::sleep(Duration::from_millis(200));
        drop(held);
    });
    std::thread::sleep(Duration::from_millis(15));

    let config = pool_config(pool, Duration::ZERO);
    let started = Instant::now();
    let result = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &greedy_params(5),
        Some(&config),
        None,
        None,
        None,
        None,
        |_, _| {},
    );
    assert!(
        matches!(result, Err(DecodeError::KvPoolExhausted)),
        "a pool that could serve this request once its holder lets go is momentary \
             exhaustion, which is retryable"
    );
    assert!(
        started.elapsed() < Duration::from_millis(50),
        "queue_wait=0 must reject on the first attempt, not retry: took {:?}",
        started.elapsed()
    );
    holder.join().unwrap();
}

/// The private path's context ceiling, and the property that makes
/// it worth having: the refusal happens before any KV is acquired
/// and before a single forward pass runs.
///
/// The refusal is for a prompt that does not fit BY ITSELF. That is
/// the only case with no output budget left to clamp to; see the
/// test below for the other outcome.
///
/// Confirmed to FAIL when the `prompt_refusal` block is removed
/// from `generate` -- the request then runs to completion and
/// returns `Ok`.
#[test]
fn a_prompt_past_the_context_ceiling_is_refused_before_any_kv_is_acquired() {
    let decoder = small_decoder();
    let prompt = String::from_utf8(vec![1u8, 2, 3, 4, 5]).unwrap();
    let pool = Arc::new(Mutex::new(KvBlockPool::new(64, 64)));
    let config = pool_config(pool.clone(), Duration::ZERO);
    let shape = KvShape::host(&decoder.config);
    // The prompt alone is 5 tokens against a ceiling of 4, so no
    // output budget exists that would make it servable.
    let ceiling = ContextCeiling::new(Some(4), shape);

    let err = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &greedy_params(5),
        Some(&config),
        None,
        None,
        Some(&ceiling),
        None,
        |_, _| panic!("no token may be emitted by a refused request"),
    )
    .expect_err("a 5-token prompt must not be admitted under a 4-position ceiling");
    match &err {
        DecodeError::KvBudgetExceeded {
            binding,
            positions,
            positions_limit,
            detail,
            ..
        } => {
            assert_eq!(*binding, frink_models::Ceiling::ContextLength.code());
            assert_eq!(*positions, 5);
            assert_eq!(*positions_limit, 4);
            // Load-bearing wording: Claude Code and OpenClaw match
            // on this text to recognise a blown context window,
            // because the Anthropic wire carries no error code.
            assert_eq!(detail, "prompt is too long: 5 tokens > 4 maximum");
        }
        other => panic!("expected a context-length refusal, got {other:?}"),
    }
    assert_eq!(err.retry_after_secs(), None, "a 400, not a retryable 503");
    assert_eq!(
        pool.lock().unwrap().free_blocks(),
        64,
        "the refusal must land before any block is taken"
    );
    assert_eq!(ceiling.refused(), 1);
}

/// The other outcome, and the one this test used to get wrong: a
/// prompt that FITS is served with `max_tokens` clamped to what
/// remains, not refused.
///
/// This test previously asserted the refusal. Refusing here turns a
/// servable request into a 400 over a `max_tokens` the caller very
/// likely never set -- which is exactly what a large default output
/// budget would make happen on every long prompt.
#[test]
fn a_prompt_that_fits_is_served_with_its_budget_clamped_rather_than_refused() {
    let decoder = small_decoder();
    let prompt = String::from_utf8(vec![1u8, 2]).unwrap();
    let shape = KvShape::host(&decoder.config);
    // 2 prompt tokens under a 4-position ceiling leaves room for 2,
    // and the request asks for 5.
    let ceiling = ContextCeiling::new(Some(4), shape);

    let mut emitted = 0usize;
    let (finish, _rows, _ids, usage) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &greedy_params(5),
        None,
        None,
        None,
        Some(&ceiling),
        None,
        |_, _| emitted += 1,
    )
    .expect("a prompt that fits must be served");
    assert_eq!(usage.completion_tokens, 2, "clamped to the room left");
    assert_eq!(finish[0].0, FinishReason::Length);
    assert_eq!(ceiling.refused(), 0, "a clamp is not a refusal");
    assert!(emitted > 0);
}

/// A request that fits the ceiling is untouched by it: the same
/// request that runs without a ceiling runs with one.
///
/// Without this, a ceiling that refused everything would still pass
/// the test above.
#[test]
fn a_request_inside_the_ceiling_is_admitted_unchanged() {
    let decoder = small_decoder();
    let prompt = String::from_utf8(vec![1u8, 2]).unwrap();
    let shape = KvShape::host(&decoder.config);
    let ceiling = ContextCeiling::new(Some(7), shape);

    let mut with = String::new();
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
        Some(&ceiling),
        None,
        |_, s| with.push_str(s),
    )
    .expect("7 positions fits a 7-position ceiling exactly");
    assert_eq!(finish[0].0, FinishReason::Length);

    let mut without = String::new();
    generate(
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
        |_, s| without.push_str(s),
    )
    .unwrap();
    assert_eq!(with, without, "an unbinding ceiling must change nothing");
    assert_eq!(ceiling.refused(), 0);
}

#[test]
fn generate_with_a_queue_wait_succeeds_once_another_holder_releases_its_blocks() {
    let decoder = small_decoder(); // 2 layers, needs 2 blocks
    let prompt = String::from_utf8(vec![1u8, 2]).unwrap();
    let pool = Arc::new(Mutex::new(KvBlockPool::new(64, 2)));

    // Hold both blocks on another thread for a short while, then
    // release them -- simulating another in-flight request that's
    // about to finish.
    let holder_pool = pool.clone();
    let holder = std::thread::spawn(move || {
        let mut held = KvCache::with_pool(1, 1, holder_pool.clone(), 0).unwrap();
        held.push(&[0.0], &[0.0]).unwrap(); // crosses into needing the second block
        std::thread::sleep(Duration::from_millis(80));
        drop(held); // returns both blocks to the pool
    });
    // Give the holder a moment to actually acquire before we try.
    std::thread::sleep(Duration::from_millis(15));

    let config = pool_config(pool.clone(), Duration::from_millis(500));
    let (finish, _rows, _ids, _usage) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &greedy_params(5),
        Some(&config),
        None,
        None,
        None,
        None,
        |_, _| {},
    )
    .unwrap();
    assert_eq!(
        finish[0].0,
        FinishReason::Length,
        "a sufficiently long queue_wait must let the request succeed once the holder releases"
    );
    holder.join().unwrap();
    assert_eq!(pool.lock().unwrap().free_blocks(), 2);
}

/// `ignore_eos` is what makes a serving benchmark's requests do the
/// same amount of work as each other. Without it they finish at
/// different lengths and the slowest percentile is whichever
/// request happened to be asked for the most tokens -- a fact about
/// the prompts, reported as a fact about the server.
#[test]
fn ignore_eos_runs_a_request_out_to_its_full_budget() {
    let render = |id: usize| char::from(b'a' + id as u8).to_string();
    // The model tries to end its turn on its third token.
    let script = [0usize, 1, 7, 2, 3, 4];
    let eos = StopTokens::from_eos(Some(7));

    let stops_early = run_scripted_with_stops(&script, render, &scripted_params(6), eos.clone());
    assert_eq!(stops_early.0, FinishReason::Stop);
    assert_eq!(stops_early.1.len(), 2, "the model ended its own turn");

    let runs_on = run_scripted_with_stops(
        &script,
        render,
        &GenerationParams {
            ignore_eos: true,
            ..scripted_params(6)
        },
        eos,
    );
    assert_eq!(runs_on.0, FinishReason::Length);
    assert_eq!(
        runs_on.1.len(),
        6,
        "exactly the budget, which is the whole point"
    );
}

/// `ignore_eos` suppresses the MODEL's set and only that. A caller
/// asking to run past the model's opinion about length is not a
/// caller withdrawing their own fence, and a benchmark that could
/// not be stopped by its own sentinel would be a footgun rather
/// than a knob.
#[test]
fn ignore_eos_does_not_withdraw_the_callers_own_stop() {
    let render = |id: usize| char::from(b'a' + id as u8).to_string();
    let script = [0usize, 1, 2, 3, 4, 5];

    let (finish, ids, _) = run_scripted_with_stops(
        &script,
        render,
        &GenerationParams {
            ignore_eos: true,
            stop_token_ids: vec![2],
            ..scripted_params(6)
        },
        StopTokens::from_eos(Some(7)),
    );
    assert_eq!(finish, FinishReason::Stop);
    assert_eq!(ids.len(), 2, "the caller's stop token still ends it");
}
