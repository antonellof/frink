//! The pages one request holds, and the window that slides over them.

use super::*;

/// The sliding-window state one paged request carries.
///
/// Present only when [`ModelConfig::uniform_sliding_window`] said every
/// layer slides. A page group holds one block in every layer, so a model
/// with even one full-attention layer cannot give a group back -- see
/// that method for why the narrowest window is the wrong answer there.
///
/// [`ModelConfig::uniform_sliding_window`]: frink_models::ModelConfig::uniform_sliding_window
pub(super) struct WindowSlide {
    pub(super) policy: WindowPolicy,
    /// Positions whose pages this request has already recycled. Behind
    /// the window, so nothing reads them again.
    pub(super) released: usize,
    /// The prefix the radix tree owns, which is shared with every other
    /// request holding it and so is never recycled however far behind
    /// the window it falls.
    pub(super) locked_prefix: usize,
    /// Decode steps taken. `decode_slide` skips step 0, whose state may
    /// still be in flight from the prefill that produced it.
    pub(super) decode_step: usize,
    pub(super) anchor: AnchorState,
    pub(super) anchor_token: Option<u32>,
}

/// Positions a sliding request may hold beyond its prompt.
///
/// This is the ceiling `frink-edge`'s own bound test asserts at every
/// step of a 100_000-token run, and it is what makes admission by the
/// window sound rather than hopeful. Each term is a real reason the
/// slide lags the cursor:
///
/// - `window` is what attention still reads;
/// - a second `window + gap` is the anchor's, which caps the threshold
///   at `anchor - window - gap` until the cursor drifts a whole window
///   past it and the anchor is dropped;
/// - `eviction_interval` is the cadence -- positions accumulate between
///   slides, which is the point of not sliding every step;
/// - two pages cover the `- page` in the threshold and the alignment
///   down to a page boundary.
pub(super) fn slide_hold_bound(window: usize, policy: &WindowPolicy) -> usize {
    2 * (window + SWA_RETAIN_GAP) + policy.eviction_interval + 2 * policy.page_size
}

/// What a request may do with the shared prefix tree.
///
/// Facts that must travel together. The salt says WHOSE pages may be
/// matched (`crate::cache_salt`) and `lora` under which scales they were
/// computed; the model is the decoder [`acquire_paged_caches`] is given.
/// `adopt` says whether any may be matched, and it is false for exactly
/// one kind of request: one scoring its own prompt.
///
/// `prompt_logprobs` needs a logit row for every prompt position, and
/// a paged prefill SKIPS whatever the tree already holds -- those
/// positions were computed by somebody else's request, so there are no
/// rows for them and scoring them would be an invention. Declining the
/// adoption makes the request prefill its whole prompt, which is what
/// it is paying for anyway. The alternative, reporting holes, was
/// refused by name for a year and is worse: a caller asked for a
/// number per position.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrefixIntent<'a> {
    pub salt: Option<u64>,
    /// `None` for the scales in force.
    pub lora: Option<&'a [f32]>,
    pub adopt: bool,
}

impl Default for PrefixIntent<'_> {
    /// The SHARED namespace, adopting. Written out rather than
    /// derived: `bool::default()` is false, and a default that
    /// declined the tree would quietly turn prefix sharing off for
    /// every caller that took it.
    fn default() -> Self {
        PrefixIntent {
            salt: None,
            lora: None,
            adopt: true,
        }
    }
}

impl<'a> PrefixIntent<'a> {
    /// Of a request: it adopts whatever its namespace holds, unless it
    /// scores its prompt and so must run every position of it.
    pub fn of(params: &'a GenerationParams) -> Self {
        PrefixIntent {
            salt: params.cache_salt,
            lora: params.lora.as_deref(),
            adopt: params.prompt_logprobs.is_none(),
        }
    }
}

/// Why a [`PagedLease::fork`] could not be taken.
///
/// Two reasons, and they send an operator to different places: one is
/// a model this deployment cannot fork at all, the other is a store
/// that is momentarily full. A single "cannot fork" would read as the
/// first when it was the second, and the second clears on its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForkRefused {
    /// The request runs a sliding window, whose slide recycles pages
    /// into a private spare list. Two sequences recycling out of one
    /// set of shared pages would read each other's later positions.
    SlidingWindow,
    /// No page groups left. Retryable, unlike the other.
    StoreExhausted,
}

impl From<ForkRefused> for DecodeError {
    fn from(why: ForkRefused) -> Self {
        DecodeError::Unsupported(format!("`n` > 1 on the paged KV store: {why}"))
    }
}

impl std::fmt::Display for ForkRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ForkRefused::SlidingWindow => write!(
                f,
                "this checkpoint slides a window over its KV, and a slid page is recycled \
                 privately rather than shared, so two sequences cannot be forked from one. \
                 Serve it without `--paged-kv`, or send the request n times"
            ),
            ForkRefused::StoreExhausted => write!(
                f,
                "the paged KV store has no free page groups for the fork; each choice past the \
                 first reserves its own generation pages up front, as admission does for the \
                 first. Retry shortly, lower `n`, or raise the page budget"
            ),
        }
    }
}

/// One request's paged KV, which returns its pages when dropped.
///
/// `PagedKvCache` has no `Drop` of its own -- releasing needs a
/// `&mut PagedKvStore` it does not hold a reference to -- so without
/// this, every refusal path and every `?` between admission and the end
/// of generation leaks the whole request's pages until the process
/// exits. `KvCache::with_pool` gets this for free from its own `Drop`;
/// the paged side has to be given it.
pub struct PagedLease {
    pub(super) caches: Vec<PagedKvCache>,
    pub(super) store: Arc<SharedPagedKv>,
    /// This sequence's page groups, in position order: `groups[i]`
    /// holds positions `[i * block_size, (i+1) * block_size)`.
    ///
    /// Held as groups rather than per-layer block ids because that is
    /// the unit the radix tree shares and reference-counts. Every entry
    /// here is one the lease must release exactly once.
    /// `None` where a sliding window has recycled the group away: that
    /// index is behind the window, nothing reads it, and its group is
    /// waiting in `spare` to back a later position.
    pub(super) groups: Vec<Option<PageGroup>>,
    /// Groups this request recycled, kept PRIVATE rather than handed
    /// back to the store.
    ///
    /// Handing them back would be the generous thing and it would also
    /// make `push` fallible again: another request could take the page
    /// this one is about to need, mid-answer, with nowhere to report it.
    /// The generosity happens once, at admission, where a sliding
    /// request asks for a window's worth instead of a whole context's --
    /// which is the larger saving anyway, and one that a refusal can
    /// still be returned from.
    pub(super) spare: Vec<PageGroup>,
    /// Groups [`Self::fork_held`] will take, acquired with the rest so
    /// that a fork at the end of the prefill cannot find the store empty
    /// ([`acquire_paged_choices`]). Whatever ends the request before the
    /// fork gives them back with the lease.
    pub(super) for_forks: Vec<PageGroup>,
    /// How many leading groups came from the radix tree rather than
    /// from a fresh allocation, and the node they were matched at.
    ///
    /// The node stays locked against eviction for as long as this lease
    /// lives, because those pages are being attended over.
    pub(super) adopted: Option<(usize, Handle)>,
    pub(super) radix: Option<Arc<Mutex<SaltedRadix>>>,
    /// This request's prefix namespace, carried so the publish at the
    /// end lands in the same tree the match at the start read from. A
    /// lease that matched in one namespace and published into another
    /// would hand a caller's continuation to everybody.
    pub(super) scope: Arc<Scope>,
    pub(super) window: Option<WindowSlide>,
}

impl Drop for PagedLease {
    fn drop(&mut self) {
        // Unlock first: while the node is locked its pages are
        // protected from eviction, and releasing our own hold before
        // unlocking would let the tree believe a page is free while
        // this lease still names it.
        if let (Some((_, node)), Some(radix)) = (self.adopted.take(), self.radix.as_ref()) {
            let freed = radix
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .unlock(&node);
            release_tree_pages(&self.store, freed);
        }
        // Every group this sequence held, adopted or fresh. A group the
        // tree also holds survives this, because its refcount does not
        // reach zero.
        //
        // `flatten` rather than `unwrap`: a slid request left holes
        // where it recycled, and those groups are in `spare`. Both
        // halves are drained, and a group is in exactly one of them, so
        // each is still released exactly once.
        for group in self.groups.drain(..).flatten() {
            self.store.release_group(group);
        }
        for group in self.spare.drain(..).chain(self.for_forks.drain(..)) {
            self.store.release_group(group);
        }
    }
}

impl PagedLease {
    /// This request's per-layer paged caches, for a caller that drives
    /// the forward itself.
    ///
    /// The lease keeps owning the page GROUPS, so taking the caches out
    /// with `mem::take` and putting them back -- which the batched
    /// decode step does, to hand the whole batch to one call -- does
    /// not disturb the accounting. Only `Drop` releases groups.
    pub fn caches_mut(&mut self) -> &mut Vec<PagedKvCache> {
        &mut self.caches
    }

    pub fn store(&self) -> &Arc<SharedPagedKv> {
        &self.store
    }

    /// Where the sequence stands. Its rows and the position its next
    /// token takes part at an image.
    pub(crate) fn at(&self) -> Cursor {
        self.caches
            .first()
            .map_or_else(Cursor::default, |c| Cursor {
                rows: CacheRows(c.seq_len()),
                next: RopePos(c.seq_len() - c.position_lag()),
            })
    }

    /// The store's page size, which every caller needs to turn groups
    /// into positions.
    pub fn block_size(&self) -> usize {
        self.store.read(0).block_size()
    }

    /// Positions this request did not have to compute.
    pub fn adopted_positions(&self, block_size: usize) -> usize {
        self.adopted
            .as_ref()
            .map(|(groups, _)| groups * block_size)
            .unwrap_or(0)
    }

    /// A second sequence starting from exactly this one's state.
    ///
    /// **Copy-on-write, at the one block that needs it.** The fork
    /// SHARES every page group whose positions are all written -- they
    /// are finished, nothing will write them again, and a refcount is
    /// what keeps them alive for both holders. What it does not share
    /// is the group holding the part-written tail: two forks both
    /// append there, and the second write would land in the first
    /// fork's context. That one group is copied, and the groups beyond
    /// it, which are reserved capacity rather than content, are taken
    /// fresh.
    ///
    /// So the cost is one page group per layer plus the generation
    /// reservation, not the whole prompt, which is the entire reason
    /// `n` exists: a 6000-token prompt forked four ways prefills once
    /// and copies four tail pages.
    ///
    /// **Every group is taken here, before a token is generated.** The
    /// decode loop's forward closure returns `Vec<f32>` and has nowhere
    /// to report a store that ran dry at token 300 of 400, which is why
    /// admission reserves a whole request's pages up front; a fork is
    /// held to the same rule and refuses in the caller's hand instead.
    ///
    /// `Err` names which of the three reasons applies, because they
    /// send an operator to different places.
    pub fn fork(&self) -> Result<PagedLease, ForkRefused> {
        self.fork_onto(|needed| {
            let mut fresh: Vec<PageGroup> = Vec::with_capacity(needed);
            for _ in 0..needed {
                let Some(group) = self.store.acquire_group() else {
                    // Hand back what this attempt took: a partial fork
                    // would hold pages nothing will ever release.
                    for group in fresh {
                        self.store.release_group(group);
                    }
                    return Err(ForkRefused::StoreExhausted);
                };
                fresh.push(group);
            }
            Ok(fresh)
        })
    }

    /// [`Self::fork`] onto pages this lease has held since admission
    /// ([`acquire_paged_choices`]), so the store is not asked again.
    pub(crate) fn fork_held(&mut self) -> Result<PagedLease, ForkRefused> {
        let mut held = std::mem::take(&mut self.for_forks);
        let fork = self.fork_onto(|needed| {
            let rest = held.len().checked_sub(needed);
            rest.map(|rest| held.split_off(rest))
                .ok_or(ForkRefused::StoreExhausted)
        });
        self.for_forks = held;
        fork
    }

    /// The one body of both: `fresh` supplies the groups the fork writes.
    pub(super) fn fork_onto(
        &self,
        fresh: impl FnOnce(usize) -> Result<Vec<PageGroup>, ForkRefused>,
    ) -> Result<PagedLease, ForkRefused> {
        if self.window.is_some() {
            // A fork would slide on its own schedule, and the slide
            // recycles groups into a PRIVATE spare list. Two sequences
            // recycling out of one set of shared pages is a
            // use-after-free that reads as another position's tokens.
            return Err(ForkRefused::SlidingWindow);
        }
        let block_size = self.block_size();
        let seq_len = self.caches.first().map(|c| c.seq_len()).unwrap_or(0);
        // Groups whose every position is written, and so are safe to
        // share. A ragged tail is NOT in this count, which is what
        // makes the copy below the only one needed.
        let shared = seq_len / block_size;
        if shared > self.groups.len() {
            return Err(ForkRefused::SlidingWindow);
        }
        let fresh = fresh(self.groups.len() - shared)?;
        let mut groups: Vec<Option<PageGroup>> = Vec::with_capacity(self.groups.len());
        for slot in &self.groups[..shared] {
            let Some(group) = *slot else {
                // A hole below the written length means a slide took a
                // page this fork would have to read.
                for group in fresh {
                    self.store.release_group(group);
                }
                return Err(ForkRefused::SlidingWindow);
            };
            self.store.retain_group(group);
            groups.push(Some(group));
        }
        // The tail group, when the length is ragged: copied rather than
        // shared, which is the whole of copy-on-write here.
        if !seq_len.is_multiple_of(block_size) {
            if let Some(Some(tail)) = self.groups.get(shared) {
                self.store.copy_group(*tail, fresh[0]);
            }
        }
        groups.extend(fresh.iter().copied().map(Some));

        let mut caches = self.caches.clone();
        for (layer, cache) in caches.iter_mut().enumerate() {
            let table: Vec<usize> = groups
                .iter()
                .map(|g| {
                    self.store
                        .group_blocks(g.expect("every slot was just filled"))[layer]
                })
                .collect();
            cache.retable(table);
        }

        Ok(PagedLease {
            caches,
            store: Arc::clone(&self.store),
            groups,
            spare: Vec::new(),
            for_forks: Vec::new(),
            // NOT inherited. The lock is one holder's, released by that
            // lease's `Drop`, and a fork that copied the field would
            // unlock a node it never locked. The adopted pages stay
            // alive for the fork through their own refcounts, which is
            // what refcounts are for.
            adopted: None,
            radix: None,
            // A fork publishes nothing and matches nothing, so its
            // namespace is never read. Carried anyway, because a field
            // that says "whose request this is" should not go missing
            // on a copy of the request.
            scope: Arc::clone(&self.scope),
            window: None,
        })
    }

    /// Whether this request's window has taken any page away.
    ///
    /// Load-bearing at publish time: a slid sequence cannot be published
    /// to the radix tree. The tree keys on a PREFIX and this sequence's
    /// prefix is exactly the part that is gone -- what it still holds is
    /// a suffix. Publishing anyway would hand the next request a page
    /// whose contents belong to a position a thousand tokens later.
    /// Whether a speculative block written into this lease can be
    /// rolled back by truncation. Not when a sliding window recycles
    /// pages behind it (a recycled page backs two indices of the table,
    /// and the rows a rollback frees may be another position's), and
    /// not for a recurrent target, whose paged state has no checkpoint
    /// yet.
    pub(crate) fn can_roll_back(&self, decoder: &Decoder) -> bool {
        !self.slides() && !decoder.config.has_recurrent_layers()
    }

    pub fn has_slid(&self) -> bool {
        self.window.as_ref().is_some_and(|w| w.released > 0)
    }

    /// Whether this lease runs a sliding window at all, slid yet or not.
    ///
    /// The batcher's preemption reads it: a windowed row's KV is shaped
    /// by WHEN each slide ran and by the anchor state riding on this
    /// lease, and a recompute from tokens reproduces neither.
    pub fn slides(&self) -> bool {
        self.window.is_some()
    }

    /// Offer one sampled token to the anchor detector.
    ///
    /// Separate from [`Self::before_step`] because the two happen at
    /// different moments: a token is observed once it has been sampled,
    /// and the slide runs before the forward that consumes it.
    pub fn observe_sampled(&mut self, token: usize, position: usize, finished: bool) {
        if let Some(w) = self.window.as_mut() {
            w.anchor
                .observe(token as u32, w.anchor_token, position, finished);
        }
    }

    /// Run one decode step's window slide, then make sure the page
    /// `position` will be written into exists.
    ///
    /// Both halves here, in this order, because they are two ends of one
    /// mechanism: the slide is what produces the spare page that the
    /// extension then installs. Splitting them would let a caller do the
    /// second without the first and quietly fall back to taking a page
    /// from the store, which is the failure this whole design removes.
    pub fn before_step(&mut self, position: usize) {
        if self.window.is_none() {
            return;
        }
        let block_size = self.block_size();
        self.slide(position, block_size);
        self.extend_to(position, block_size);
        // `debug_assert!` still TYPE-CHECKS its argument in release, so
        // calling a `#[cfg(debug_assertions)]` method from inside one
        // does not compile without debug assertions. The cfg has to be
        // on the call, not only on the definition.
        #[cfg(debug_assertions)]
        debug_assert!(
            self.tables_match_groups(),
            "a sliding lease must own every block its tables name"
        );
    }

    pub(super) fn slide(&mut self, position: usize, block_size: usize) {
        let Some(w) = self.window.as_mut() else {
            return;
        };
        w.decode_step += 1;
        let request = SlidingRequest {
            position,
            already_released: w.released,
            locked_prefix: w.locked_prefix,
            decode_step: w.decode_step,
        };
        // `forward_iter` and `decode_step` are the same counter here:
        // one request's cadence is its own step count. A batched engine
        // that wanted every row to slide on the same iteration would
        // pass the batcher's counter instead, and the policy would
        // still be this one.
        let Some(decision) =
            decode_slide(&request, w.anchor.anchor_len(), &w.policy, w.decode_step)
        else {
            return;
        };
        if decision.drop_anchor {
            w.anchor.clear();
        }
        if decision.frees_nothing() {
            return;
        }
        // Both ends are page-aligned -- `free_from` is the previous
        // `free_to` or the locked prefix, `free_to` is aligned down --
        // so this divides exactly and never half-frees a page.
        let (from, to) = (
            decision.free_from / block_size,
            decision.free_to / block_size,
        );
        for slot in &mut self.groups[from..to] {
            if let Some(group) = slot.take() {
                self.spare.push(group);
            }
        }
        w.released = decision.free_to;
    }

    /// Installs a page at the index `position` belongs to, if the block
    /// tables do not reach that far yet.
    ///
    /// Recycled spare first, a fresh group from the store second. The
    /// order matters more than the fallback ever firing: taking the
    /// spare is what keeps a long generation's footprint flat, and the
    /// store acquire is there so that `groups` stays the *only* owner of
    /// every block in the tables. Letting `PagedKvCache::push` grow a
    /// table by itself would acquire a block this lease never records,
    /// and `Drop` releases what `groups` names -- so that block would be
    /// gone until the process exits.
    ///
    /// Extending nothing when the store is empty too is the one clean
    /// answer left: the tables are unchanged, and the caller's `reserve`
    /// refuses having taken nothing.
    pub(super) fn extend_to(&mut self, position: usize, block_size: usize) {
        let index = position / block_size;
        while self.groups.len() <= index {
            let Some(group) = self.spare.pop().or_else(|| self.store.acquire_group()) else {
                return;
            };
            // A recycled group's physical blocks now back two table
            // indices: the stale one the slide emptied, and this one.
            // Safe precisely because the stale index is behind the
            // window and the kernel never reads it -- see
            // `PagedKvCache::append_block`.
            self.install_group(group);
        }
    }

    /// Appends `group` to every layer's block table and to `groups`, the
    /// one record `Drop` releases from. The only way a lease takes a
    /// page after it was acquired, so a table entry no group accounts
    /// for cannot be written.
    pub(super) fn install_group(&mut self, group: PageGroup) {
        let blocks = self.store.group_blocks(group);
        for (cache, &block) in self.caches.iter_mut().zip(&blocks) {
            cache.append_block(block);
        }
        self.groups.push(Some(group));
    }

    /// Positions this lease's pages can hold: how far a forward may
    /// write before it needs [`Self::grow_to`]. For a lease that does
    /// not slide; a sliding one extends itself (`before_step`).
    pub(crate) fn capacity(&self) -> usize {
        self.groups.len() * self.block_size()
    }

    /// Takes the page groups `positions` positions need, for a lease
    /// acquired for less than its whole answer (the batcher's lazy
    /// growth, `serving::batch::growth`). All or nothing as far as the
    /// caller can tell: on `Err` the tables may hold some of the new
    /// groups, which are this lease's and back later positions, and
    /// none of what was asked is promised.
    ///
    /// Short of groups, it first takes back pages only the radix tree
    /// holds ([`reclaim_from_tree`]), as admission does: a page nobody
    /// is reading is cheaper to give up than a running answer.
    pub(crate) fn grow_to(&mut self, positions: usize) -> Result<(), PagedStoreExhausted> {
        debug_assert!(
            !self.slides(),
            "a sliding lease extends itself before each step, from its own spare pages"
        );
        let block_size = self.block_size();
        let want = positions.div_ceil(block_size);
        while self.groups.len() < want {
            if let Some(group) = self.store.acquire_group() {
                self.install_group(group);
                continue;
            }
            let short = want - self.groups.len();
            let reclaimed = self.radix.as_ref().map_or(0, |radix| {
                reclaim_from_tree(radix, &self.store, short, block_size)
            });
            if reclaimed == 0 {
                return Err(PagedStoreExhausted);
            }
        }
        Ok(())
    }

    /// Every cache's block table names exactly the groups this lease
    /// holds, in order.
    ///
    /// The property the whole recycling scheme rests on: `Drop` releases
    /// `groups`, so a table entry that no group accounts for is a leaked
    /// page and a group no table names is a page nothing can read.
    #[cfg(debug_assertions)]
    pub(super) fn tables_match_groups(&self) -> bool {
        self.caches
            .iter()
            .all(|c| c.block_table().len() == self.groups.len())
    }
}
