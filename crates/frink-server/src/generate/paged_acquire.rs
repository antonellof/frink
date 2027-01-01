//! Taking pages for a request, and giving a finished prompt to the
//! prefix tree.

use super::*;

/// How many page groups a request must hold to run to `max_seq_len`
/// without ever asking the store for another one.
///
/// Without a window that is the whole sequence, and reserving it all up
/// front is not an optimisation -- it is what makes the decode loop's
/// signature honest. `sample_until_stop` takes a closure returning
/// `Vec<f32>`, with nowhere to report a store that ran dry at token 300
/// of 400, the same reason `acquire_pooled_caches` sizes each layer for
/// the most it will hold rather than growing (a real panic in live
/// testing).
///
/// WITH a window the answer is the prompt plus a bound, because the
/// slide gives pages back to this request faster than decode consumes
/// them. The prompt term is not a window's worth: prefill materialises
/// positions `0..prompt_len` to reuse the one prefill kernel
/// (`PagedKvCache::to_contiguous`), so every prompt page must still be
/// there while it runs. What the window removes is the *generation*
/// term -- a 4k-window model answering 100k tokens holds its prompt and
/// a window, not a prompt and 100k.
///
/// `prompt_len + bound` is safe at every position, in two cases. Below
/// `prompt_len + bound` it is trivially safe, since nothing is ever
/// released. Above it, `frink-edge`'s own ceiling applies -- the one
/// its bound test asserts at every step of a 100_000-token run -- and
/// the live span is at most `bound` on its own.
pub(super) fn paged_groups_needed(
    max_seq_len: usize,
    prompt_len: usize,
    block_size: usize,
    window: Option<&WindowPolicy>,
) -> usize {
    paged_hold_positions(max_seq_len, prompt_len, block_size, window)
        .div_ceil(block_size)
        .max(1)
}

/// The same answer in POSITIONS, which is the unit the batch
/// scheduler's block budget speaks.
///
/// One function for both because they are one decision. The budget
/// bounds how many requests the server admits at once and the store
/// bounds whether each of them can run; a budget that priced a windowed
/// request at its whole context would keep refusing admissions the
/// store would happily serve, and the two would disagree about the same
/// server.
///
/// The extra page is slack over the bound, and the `min` is what stops
/// a short request from being made *more* expensive by being windowed.
pub(crate) fn paged_hold_positions(
    max_seq_len: usize,
    prompt_len: usize,
    block_size: usize,
    window: Option<&WindowPolicy>,
) -> usize {
    let Some(policy) = window else {
        return max_seq_len;
    };
    (prompt_len + slide_hold_bound(policy.sliding_window, policy) + block_size).min(max_seq_len)
}

/// The window policy a paged request runs under on this model, or
/// `None` when it may not slide at all.
pub(crate) fn paged_window_policy(
    decoder: &Decoder,
    config: &PagedKvConfig,
) -> Option<WindowPolicy> {
    let block_size = config.store.read(0).block_size();
    decoder
        .config
        .uniform_sliding_window()
        .map(|w| WindowPolicy::new(w, block_size).with_eviction_interval(config.slide_interval))
}

/// Reserves everything this request can need up front, retrying until
/// `config.queue_wait` elapses.
///
/// "Everything it can need" is [`paged_groups_needed`], which is the
/// whole sequence for a full-attention model and prompt-plus-a-window
/// for a sliding one. A request that cannot fit is refused here, before
/// any work, rather than dying halfway through an answer.
pub(crate) fn acquire_paged_caches(
    decoder: &Decoder,
    config: &PagedKvConfig,
    prompt: impl Into<PromptKey>,
    max_seq_len: usize,
    intent: PrefixIntent<'_>,
) -> Result<PagedLease, PagedStoreExhausted> {
    acquire_paged_choices(decoder, config, prompt, max_seq_len, 1, intent)
}

/// [`acquire_paged_caches`] for a prompt that `choices` sequences will go
/// on from: the lease also holds what its forks will write
/// ([`PagedLease::fork_held`]), or nothing is taken at all.
pub(crate) fn acquire_paged_choices(
    decoder: &Decoder,
    config: &PagedKvConfig,
    prompt: impl Into<PromptKey>,
    max_seq_len: usize,
    choices: usize,
    // Which prefix namespace of `decoder` this request may match in,
    // and whether it may match at all.
    intent: PrefixIntent<'_>,
) -> Result<PagedLease, PagedStoreExhausted> {
    let prompt = prompt.into();
    let scope = Arc::new(Scope::of(decoder, intent.lora, intent.salt));
    let block_size = config.store.read(0).block_size();
    let deadline = Instant::now() + config.queue_wait;

    // Consult the tree ONCE, before the retry loop. A match locks the
    // node, so re-matching per attempt would take a second lock on the
    // same node and the unlock on drop would balance only one of them,
    // leaving the prefix pinned forever.
    let adopted = match config.tree_for(decoder).filter(|_| intent.adopt) {
        Some(radix) => {
            let rows = Rows::from(&prompt);
            let mut tree = radix.lock().unwrap_or_else(|p| p.into_inner());
            let m = tree.match_prefix(&scope, &rows);
            let cached_len = paged_admit::adoptable(&rows, m.cached_len, block_size);
            if let Some(handle) = m.handle.filter(|_| cached_len > 0) {
                tree.lock(&handle);
                // One index per TOKEN, so consecutive tokens in a page
                // repeat its group. Step by `block_size` to get each
                // group once, in position order.
                let per_token = tree.matched_indices(&handle);
                let groups: Vec<PageGroup> = per_token[..cached_len]
                    .iter()
                    .step_by(block_size)
                    .map(|&g| PageGroup(g))
                    .collect();
                Some((cached_len, handle, groups))
            } else {
                None
            }
        }
        None => None,
    };
    // Every adopted group gains a holder for the life of this lease.
    if let Some((_, _, groups)) = adopted.as_ref() {
        for &g in groups {
            config.store.retain_group(g);
        }
    }
    let (cached_len, node, adopted_groups) = match adopted {
        Some((len, node, groups)) => (len, Some(node), groups),
        None => (0, None, Vec::new()),
    };

    // A model whose layers do not all slide by the same window cannot
    // give a page group back at all: the group holds a block in every
    // layer, and a full-attention layer still reads position 0.
    let policy = paged_window_policy(decoder, config);

    // Only what the adopted prefix does not already cover.
    let total_groups =
        paged_groups_needed(max_seq_len, prompt.rows().0, block_size, policy.as_ref());
    let own = total_groups.saturating_sub(adopted_groups.len());
    let forks = paged_admit::fork_groups(total_groups, prompt.rows().0, block_size, choices);
    let need = own.saturating_add(forks);
    let make_window = || {
        policy.map(|policy| WindowSlide {
            policy,
            released: 0,
            // The adopted prefix is the tree's, shared with every other
            // request holding it, so the slide floors here rather than
            // at zero.
            locked_prefix: cached_len,
            decode_step: 0,
            anchor: AnchorState::new(),
            anchor_token: config.anchor_token,
        })
    };

    loop {
        let mut fresh: Vec<PageGroup> = Vec::new();
        while fresh.len() < need {
            match config.store.acquire_group() {
                Some(g) => fresh.push(g),
                None => break,
            }
        }
        if fresh.len() == need {
            let for_forks = fresh.split_off(own);
            let mut groups = adopted_groups;
            groups.extend(fresh);
            let caches = seed_caches(decoder, config, &groups, &prompt, cached_len);
            return Ok(PagedLease {
                caches,
                store: Arc::clone(&config.store),
                groups: groups.into_iter().map(Some).collect(),
                spare: Vec::new(),
                for_forks,
                adopted: node.map(|n| (cached_len / block_size, n)),
                radix: config.tree_for(decoder).cloned(),
                scope,
                window: make_window(),
            });
        }
        // Give back what this attempt took before waiting, or a
        // request that never fits holds pages the requests that would
        // fit are waiting for.
        let short = need - fresh.len();
        for g in fresh {
            config.store.release_group(g);
        }
        // THEN reclaim from the tree, which is the only thing that ever
        // gives these pages back.
        //
        // `publish_to_radix` retains a group for every page it hands
        // the tree, and nothing released them, so the pool shrank
        // monotonically: a long-running server ended up refusing
        // requests that fit, while the tree sat on pages no request was
        // reading. `evict` was written for exactly this call (its own
        // doc says asking for more than `evictable_size` means "the
        // admission arithmetic promised memory the cache never had")
        // and had no caller at all.
        //
        // Only unlocked nodes are evictable, so a prefix some live
        // lease adopted cannot be taken out from under it. The adopted
        // node above is locked before this point for that reason.
        let reclaimed = config.radix.as_ref().map_or(0, |radix| {
            reclaim_from_tree(radix, &config.store, short, block_size)
        });
        // Reclaiming is PROGRESS, not waiting, so retry immediately
        // rather than charging it against the deadline. A caller with
        // `queue_wait = 0` would otherwise evict and then give up
        // without ever trying the pages it just freed, which is a
        // refusal with the memory sitting right there.
        //
        // This terminates: every pass either frees at least one group
        // or falls through to the deadline, and `evictable_size` only
        // shrinks.
        if reclaimed > 0 {
            continue;
        }
        let now = Instant::now();
        if now >= deadline {
            // The adopted groups and the tree lock go back through the
            // lease's own Drop, which is why they are handed to one
            // here rather than released by hand: one release path, not
            // two that must agree.
            drop(PagedLease {
                caches: Vec::new(),
                store: Arc::clone(&config.store),
                groups: adopted_groups.into_iter().map(Some).collect(),
                spare: Vec::new(),
                for_forks: Vec::new(),
                adopted: node.map(|n| (cached_len / block_size, n)),
                radix: config.tree_for(decoder).cloned(),
                scope,
                window: make_window(),
            });
            return Err(PagedStoreExhausted);
        }
        std::thread::sleep(Duration::from_millis(10).min(deadline - now));
    }
}

/// Evicts up to `short_groups` page groups' worth of unlocked prefixes
/// from the radix tree and hands their pages back to `store`. Returns
/// how many groups it released: zero means the tree had nothing left
/// to give.
///
/// One function for admission ([`acquire_paged_caches`]) and for a
/// lease growing mid-answer ([`PagedLease::grow_to`]), because both are
/// the same shortage: the tree retains a page for everything it was
/// published, and nothing but this gives those pages back.
pub(super) fn reclaim_from_tree(
    radix: &Mutex<SaltedRadix>,
    store: &SharedPagedKv,
    short_groups: usize,
    block_size: usize,
) -> usize {
    let freed = {
        let mut tree = radix.lock().unwrap_or_else(|p| p.into_inner());
        // The tree counts TOKENS and the shortfall is in GROUPS, one
        // block per group. Never ask for more than it holds unlocked:
        // `evict` panics on that, by design, because it means the
        // caller's arithmetic was wrong.
        let want = (short_groups * block_size).min(tree.evictable_size());
        tree.evict(want)
    };
    release_tree_pages(store, freed)
}

/// Releases the groups the tree let go of, and returns how many.
///
/// The tree names one group per TOKEN, so a page repeats across its
/// block. Each is released ONCE or the store's refcount underflows.
pub(super) fn release_tree_pages(store: &SharedPagedKv, per_token: Vec<u32>) -> usize {
    let groups: BTreeSet<u32> = per_token.into_iter().collect();
    for &g in &groups {
        store.release_group(PageGroup(g));
    }
    groups.len()
}

/// Installs the per-layer block tables for `groups`, with `cached_len`
/// rows of `prompt` already computed.
pub(super) fn seed_caches(
    decoder: &Decoder,
    config: &PagedKvConfig,
    groups: &[PageGroup],
    prompt: &PromptKey,
    cached_len: usize,
) -> Vec<PagedKvCache> {
    let block_size = config.store.read(0).block_size();
    let layout = decoder
        .embedding_rows()
        .map_or(RowLayout::Text, |rows| rows.layout);
    let RopePos(next) = prompt.cursor_at(CacheRows(cached_len), layout).next;
    // A group holds one block per layer cache (the adapter switch's
    // router layer included, `ModelConfig::kv_layer_count`), so cache
    // `l`'s table is the `l`th block of each group, in order.
    let per_group: Vec<Vec<usize>> = groups
        .iter()
        .map(|&g| config.store.group_blocks(g))
        .collect();
    (0..decoder.config.kv_layer_count())
        .map(|layer| {
            let table: Vec<usize> = per_group.iter().map(|blocks| blocks[layer]).collect();
            let mut cache = PagedKvCache::new();
            cache.adopt_blocks(table, cached_len, block_size);
            if next != cached_len {
                cache.resume_at(next);
            }
            cache
        })
        .collect()
}

/// Publishes this request's pages under its full token sequence, so the
/// next request sharing the prefix adopts them instead of recomputing.
///
/// The duplicate count `insert_prefix` returns is the load-bearing
/// part: it is not "how much I stored", it is "how much you must free".
/// Another request published the same prefix while this one was
/// generating, the tree kept ITS pages, and ours for that span are now
/// unreferenced by the tree. Dropping them on the floor is the classic
/// leak in this shape of cache.
pub(crate) fn publish_to_radix(
    lease: &mut PagedLease,
    sequence: impl Into<Rows>,
    block_size: usize,
) {
    let Some(radix) = lease.radix.clone() else {
        return;
    };
    // A sequence whose window slid has given its prefix away, and a
    // prefix is exactly what the tree keys on. What it still holds is a
    // suffix at the cursor; publishing it would hand the next request
    // pages whose contents belong to positions far past the ones it
    // matched on.
    if lease.has_slid() {
        return;
    }
    let rows = sequence.into();
    // One index per row: each position names the group holding it.
    let mut per_token: Vec<u32> = Vec::with_capacity(rows.len());
    for (i, group) in lease.groups.iter().enumerate() {
        let group = group.expect("a lease that has not slid holds every group it names");
        let covered = block_size.min(rows.len().saturating_sub(i * block_size));
        for _ in 0..covered {
            per_token.push(group.0);
        }
    }
    if per_token.len() < rows.len() {
        // More rows than pages held: nothing coherent to publish.
        return;
    }
    let result = {
        let mut tree = radix.lock().unwrap_or_else(|p| p.into_inner());
        tree.insert_prefix(&lease.scope, &rows, &per_token[..rows.len()])
    };
    // The tree now holds a reference to every group it kept, so those
    // survive this lease's own release.
    let kept = result.cached_len / block_size..result.inserted_len / block_size;
    for i in kept {
        if let Some(Some(g)) = lease.groups.get(i) {
            lease.store.retain_group(*g);
        }
    }
}
