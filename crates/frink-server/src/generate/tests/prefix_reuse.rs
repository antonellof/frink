//! What a repeated prefix saves, and what it reports.

use super::*;

#[test]
fn usage_reports_both_phases_and_a_time_to_first_token() {
    let decoder = small_decoder();
    let prompt = String::from_utf8(vec![1u8, 2, 3]).unwrap();
    let (_finish, _rows, _ids, usage) = generate(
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
        |_, _| {},
    )
    .unwrap();

    assert_eq!(usage.prompt_tokens, 3);
    assert_eq!(usage.completion_tokens, 5);
    let prefill = usage.prompt_eval_duration_ms.expect("prefill timed");
    let decode = usage.generation_duration_ms.expect("decode timed");
    let ttft = usage.time_to_first_token_ms.expect("first token timed");
    // TTFT is measured from the start of prefill, so it can never be
    // shorter than prefill, and the first of five tokens must land
    // before the decode loop finishes all five.
    assert!(ttft >= prefill, "ttft {ttft} < prefill {prefill}");
    assert!(
        ttft <= prefill + decode + 1.0,
        "ttft {ttft} exceeds the whole request"
    );
}

#[test]
fn cached_tokens_distinguishes_a_miss_from_an_absent_prefix_cache() {
    let decoder = small_decoder();
    let prompt = String::from_utf8(vec![1u8, 2, 3]).unwrap();

    let (_f, _rows, _ids, no_cache) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &greedy_params(2),
        None,
        None,
        None,
        None,
        None,
        |_, _| {},
    )
    .unwrap();
    assert_eq!(no_cache.cached_tokens, None, "no prefix cache configured");

    let pc = Mutex::new(PrefixCache::new(4));
    let (_f, _rows, _ids, miss) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &greedy_params(2),
        None,
        None,
        Some(&pc),
        None,
        None,
        |_, _| {},
    )
    .unwrap();
    assert_eq!(miss.cached_tokens, Some(0), "cache consulted, missed");

    // Second turn extends the first: three prompt tokens are reused.
    let longer = String::from_utf8(vec![1u8, 2, 3, 9]).unwrap();
    let (_f, _rows, _ids, hit) = generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &longer,
        &greedy_params(2),
        None,
        None,
        Some(&pc),
        None,
        None,
        |_, _| {},
    )
    .unwrap();
    assert_eq!(hit.cached_tokens, Some(3));
}

#[test]
fn prefix_cache_reuses_a_shared_prefix_and_produces_the_same_output_as_a_fresh_run() {
    let decoder = small_decoder();
    let prompt1 = String::from_utf8(vec![1u8, 2, 3]).unwrap();
    let pc = Mutex::new(PrefixCache::new(4));

    let mut out1 = String::new();
    generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt1,
        &greedy_params(5),
        None,
        None,
        Some(&pc),
        None,
        None,
        |_, s| out1.push_str(s),
    )
    .unwrap();
    assert_eq!(pc.lock().unwrap().stats().misses, 1);

    // prompt2's tokens (raw bytes, via ByteTokenizer) start with
    // prompt1's exact bytes -- the common multi-turn-chat shape.
    let prompt2 = String::from_utf8(vec![1u8, 2, 3, 9, 9]).unwrap();

    let mut out2_with_cache = String::new();
    generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt2,
        &greedy_params(5),
        None,
        None,
        Some(&pc),
        None,
        None,
        |_, s| out2_with_cache.push_str(s),
    )
    .unwrap();
    let stats = pc.lock().unwrap().stats();
    assert_eq!(stats.hits, 1, "prompt2 must hit the stored prompt1 entry");
    assert_eq!(stats.total_positions_reused, 3);

    let mut out2_fresh = String::new();
    generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt2,
        &greedy_params(5),
        None,
        None,
        None,
        None,
        None,
        |_, s| out2_fresh.push_str(s),
    )
    .unwrap();

    assert_eq!(
            out2_with_cache, out2_fresh,
            "restoring from the prefix cache must produce identical output to processing the whole prompt from scratch"
        );
}

#[test]
fn an_exact_repeat_of_an_entry_stored_without_logits_recomputes_them() {
    // About a KV cache in host memory; Metal attention keeps it on the device.
    let _host = frink_core::weight_matrix::HostScope::new();
    // A greedy Metal decode leaves only the argmax, so its entry
    // carries KV and no logit row. A query matching all of it must
    // back off one position rather than sample from nothing.
    let decoder = small_decoder();
    let prompt = String::from_utf8(vec![1u8, 2, 3]).unwrap();
    let pc = Mutex::new(PrefixCache::new(4));
    let mut caches = decoder.config.new_kv_caches();
    for (pos, tok) in [1usize, 2, 3].into_iter().enumerate() {
        decoder.forward_token(tok, pos, &mut caches);
    }
    pc.lock().unwrap().store_scoped(
        vec![1, 2, 3].into(),
        caches,
        None,
        Scope::of(&decoder, None, None),
    );

    let run = |cache: Option<&Mutex<PrefixCache>>| {
        let mut out = String::new();
        generate(
            &decoder,
            &ServerTokenizer::Byte,
            &StopTokens::default(),
            None,
            &prompt,
            &greedy_params(5),
            None,
            None,
            cache,
            None,
            None,
            |_, s| out.push_str(s),
        )
        .unwrap();
        out
    };
    let restored = run(Some(&pc));
    let stats = pc.lock().unwrap().stats();
    assert_eq!((stats.hits, stats.total_positions_reused), (1, 3));
    assert_eq!(restored, run(None));
}

#[test]
fn prefix_cache_exact_repeat_skips_prompt_processing_via_pending_logits() {
    let decoder = small_decoder();
    let prompt = String::from_utf8(vec![1u8, 2, 3]).unwrap();
    let pc = Mutex::new(PrefixCache::new(4));

    let mut out1 = String::new();
    generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &greedy_params(5),
        None,
        None,
        Some(&pc),
        None,
        None,
        |_, s| out1.push_str(s),
    )
    .unwrap();

    // The exact same prompt again: the stored entry's `tokens` (the
    // full prompt+completion from the first call) starts with this
    // exact prompt, so this only matches the prompt-length prefix
    // of a longer stored entry, not an exact full-entry match --
    // covering the "no pending_logits available" fallback path,
    // not the zero-forward-pass shortcut. Still must produce
    // identical output to a from-scratch run.
    let mut out2_with_cache = String::new();
    generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &greedy_params(5),
        None,
        None,
        Some(&pc),
        None,
        None,
        |_, s| out2_with_cache.push_str(s),
    )
    .unwrap();

    let mut out2_fresh = String::new();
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
        |_, s| out2_fresh.push_str(s),
    )
    .unwrap();

    assert_eq!(out2_with_cache, out2_fresh);
}

#[test]
fn prefix_cache_is_not_consulted_when_a_kv_pool_is_configured() {
    let decoder = small_decoder(); // 2 layers
    let prompt = String::from_utf8(vec![1u8, 2, 3]).unwrap();
    let pc = Mutex::new(PrefixCache::new(4));
    let pool = Arc::new(Mutex::new(KvBlockPool::new(64, 2)));
    let config = pool_config(pool, Duration::ZERO);

    generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &greedy_params(5),
        Some(&config),
        None,
        Some(&pc),
        None,
        None,
        |_, _| {},
    )
    .unwrap();
    generate(
        &decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        &prompt,
        &greedy_params(5),
        Some(&config),
        None,
        Some(&pc),
        None,
        None,
        |_, _| {},
    )
    .unwrap();

    let stats = pc.lock().unwrap().stats();
    assert_eq!(
        stats.hits + stats.misses,
        0,
        "prefix cache must never be consulted while a KV pool is configured"
    );
}

/// Published prefixes must come BACK, or a long-running server
/// refuses requests that fit.
///
/// `publish_to_radix` retains a page group for every page it hands
/// the tree, and nothing released them: `RadixCache::evict` had no
/// caller anywhere. So the pool shrank monotonically, and a server
/// that had been up long enough started answering
/// `PagedStoreExhausted` while the tree sat on pages no request was
/// reading.
///
/// This asserts the POOL recovers, not that `evict` was called. A
/// test that only checks the call happened proves nothing about a
/// leak, which is how this one survived having 33 tests around it.
#[test]
fn published_prefixes_are_reclaimed_under_pressure() {
    let decoder = small_decoder();
    let block_size = 4;
    // Small on purpose: enough for a few prompts at once, so the
    // pool must be recycled rather than merely large.
    let config = paged_config_with_radix(&decoder, block_size, 24, true);
    let free_before = config.store.free_groups();
    assert!(free_before > 0, "the fixture must start with free pages");

    // Each prompt is distinct, so every one publishes a NEW prefix
    // and none of them can be adopted from an earlier one. Without
    // eviction the tree accumulates all of them and the pool runs
    // dry.
    for round in 0..40u32 {
        let tokens: Vec<usize> = (0..12).map(|i| (round * 100 + i) as usize).collect();
        let mut lease = acquire_paged_caches(
            &decoder,
            &config,
            &tokens,
            tokens.len() + 8,
            PrefixIntent::default(),
        )
        .expect("admission must keep succeeding once the tree can be evicted");
        publish_to_radix(&mut lease, &tokens, block_size);
        drop(lease);
    }

    // The pool is whole again: every page either sits in the tree
    // as evictable or is free, and nothing has leaked.
    let tree_holds = {
        let tree = config
            .radix
            .as_ref()
            .expect("configured with a tree")
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        tree.total_size().div_ceil(block_size)
    };
    assert_eq!(
        config.store.free_groups() + tree_holds,
        free_before,
        "every page must be free or accounted for in the tree: \
             free={} tree={} started={free_before}",
        config.store.free_groups(),
        tree_holds
    );
}

/// A page of the shared tree holds K and V rows and no recurrent state, so
/// a model that has one computes its whole prompt again rather than go on
/// from rows whose state is gone. LFM2's convolution keeps its inputs as
/// rows, so its pages are shared.
///
/// Sabotage: let `tree_for` answer for every model; each recurrent one
/// answers the repeat from a fresh state.
#[test]
fn a_recurrent_state_is_never_left_behind_by_a_shared_page() {
    for (name, shares) in [
        ("falcon_h1", false),
        ("granitehybrid", false),
        ("qwen35", false),
        ("quark", false),
        ("quark_global_first", false),
        ("lfm2", true),
    ] {
        let decoder = fixture_decoder(name);
        let config = paged_config_with_radix(&decoder, 4, 64, true);
        let ids = [11u8, 29, 21, 26, 13, 47, 22, 12, 31, 9, 18, 40, 7, 33];
        let prompt = String::from_utf8(ids.to_vec()).unwrap();
        let run = |paged: Option<&PagedKvConfig>| {
            let mut text = String::new();
            let (_, _, ids, usage) = generate(
                &decoder,
                &ServerTokenizer::Byte,
                &StopTokens::default(),
                None,
                &prompt,
                &run_to_completion(16),
                None,
                paged,
                None,
                None,
                None,
                |_, s| text.push_str(s),
            )
            .expect("generates");
            (text, ids, usage.cached_tokens.unwrap_or(0))
        };
        let (want, want_ids, _) = run(None);
        for round in 0..3 {
            let (text, ids, cached) = run(Some(&config));
            eprintln!(
                "{name}, request {round}: {cached} cached, same {}",
                ids == want_ids
            );
            assert_eq!((&text, &ids), (&want, &want_ids), "{name}, request {round}");
            assert_eq!(cached > 0, shares && round > 0, "{name}, request {round}");
        }
    }
}
