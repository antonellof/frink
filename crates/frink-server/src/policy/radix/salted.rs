//! One radix prefix cache per namespace: a caller, a model and its LoRA
//! scales ([`Scope`]).
//!
//! [`RadixCache`] walks one tree keyed by token ids, so every request
//! that sends the same leading tokens is served the same pages. That
//! is what a prefix cache is for, and it is also why `cache_salt` was
//! refused on the paged store: the field promises a caller that their
//! pages are theirs, and the tree had no namespace to scope a lookup
//! to.
//!
//! A namespace is a whole tree here, not a synthetic prefix inside
//! one. A prefix would have been cheaper and wrong: the tree matches
//! whole PAGES, so prepending anything shifts every page boundary and
//! the indices it stores stop lining up with the positions the caller
//! adopts.
//!
//! The same holds for the weights. The tree lives as long as the server,
//! and a page computed by another model, or under other LoRA scales, is
//! another answer to the same tokens.
//!
//! # What is shared and what is not
//!
//! The PAGES are one pool. A namespace does not get its own memory,
//! and eviction reaches across all of them, or one idle tenant could
//! hold pages a busy one needs.
//!
//! What is not shared is the lookup: a request can only match nodes in
//! its own tree, and the unsalted namespace (`None`) is its own tree
//! too.
//!
//! # When a model is swapped out
//!
//! No request to another model can match its pages, so the tree gives
//! them back at once ([`SaltedRadix::retire`]). What a request is still
//! reading goes with its last reader, and what such a request publishes
//! when it ends is not taken.
//!
//! # Eviction is round-robin across namespaces, LRU inside one
//!
//! Each tree keeps its own logical clock, ticked once per walk of
//! THAT tree, so two namespaces' timestamps are two counters that
//! never tick together and comparing them would order by how busy a
//! tenant is rather than by age. So a namespace is asked for its
//! least-recently-matched node, one at a time, in turn.
//!
//! That is also the better policy for the case the field exists for:
//! under a global LRU one busy caller evicts every quiet caller's
//! prefix, which is the noisy-neighbour problem `cache_salt` is meant
//! to bound.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use frink_models::prefix_cache::Scope;

use super::rows::RowsRef;
use super::{align_down, NodeId, RadixCache};

/// A node, and which namespace's tree it lives in.
///
/// One value rather than two arguments, because a `NodeId` from one
/// tree used against another names a different node and the error is
/// silent: the lock would land on a stranger's prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Handle {
    pub scope: Arc<Scope>,
    pub node: NodeId,
}

/// What a salted match found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaltedMatch {
    pub cached_len: usize,
    /// `None` when nothing matched.
    pub handle: Option<Handle>,
}

/// What a salted insert did. Mirrors `InsertResult`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SaltedInsert {
    pub cached_len: usize,
    pub inserted_len: usize,
}

/// Radix prefix caches, one per [`Scope`], over one page pool.
#[derive(Debug)]
pub struct SaltedRadix {
    page_size: usize,
    /// Created on first use. A namespace nobody has sent a request
    /// under costs nothing, so a deployment with a salt per tenant
    /// pays for the tenants it has.
    /// One that has been evicted to nothing is dropped again, or every
    /// LoRA scale a request ever asked for would leave a tree behind.
    namespaces: HashMap<Arc<Scope>, RadixCache>,
    /// The order namespaces were first seen, so the round-robin below
    /// is reproducible rather than dependent on hash iteration order.
    order: Vec<Arc<Scope>>,
    /// Where the next eviction round starts, so two calls in a row do
    /// not both take from the same namespace.
    evict_cursor: usize,
    /// Models that no longer serve ([`Decoder::instance`], never used
    /// twice).
    ///
    /// [`Decoder::instance`]: frink_models::Decoder::instance
    retired: HashSet<u64>,
}

impl SaltedRadix {
    pub fn new(page_size: usize) -> Self {
        SaltedRadix {
            page_size,
            namespaces: HashMap::new(),
            order: Vec::new(),
            evict_cursor: 0,
            retired: HashSet::new(),
        }
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    fn tree(&mut self, scope: &Arc<Scope>) -> &mut RadixCache {
        if !self.namespaces.contains_key(scope) {
            self.order.push(Arc::clone(scope));
            self.namespaces
                .insert(Arc::clone(scope), RadixCache::new(self.page_size));
        }
        self.namespaces.get_mut(scope).expect("just inserted")
    }

    /// The tree a [`Handle`] came from: it holds at least the node the
    /// handle names.
    fn held(&mut self, handle: &Handle) -> &mut RadixCache {
        self.namespaces
            .get_mut(&handle.scope)
            .expect("a handle names a namespace that holds its node")
    }

    /// The longest already-computed prefix of `rows` IN THIS
    /// namespace. Asking creates none, as [`Self::cached_len`] does not.
    pub fn match_prefix<'a>(
        &mut self,
        scope: &Arc<Scope>,
        rows: impl Into<RowsRef<'a>>,
    ) -> SaltedMatch {
        let found = self
            .namespaces
            .get_mut(scope)
            .map(|cache| cache.match_prefix(rows))
            .filter(|m| m.cached_len > 0);
        SaltedMatch {
            cached_len: found.as_ref().map_or(0, |m| m.cached_len),
            handle: found.map(|m| Handle {
                scope: Arc::clone(scope),
                node: m.node,
            }),
        }
    }

    /// How much of `rows` this namespace already holds, without
    /// touching any tree.
    ///
    /// `&self`, deliberately: an admission policy ranks jobs it may
    /// not admit, and a peek that created a namespace would make the
    /// map grow with every scope that was ever CONSIDERED. A namespace
    /// nobody has stored into holds nothing, which is the same answer.
    pub fn cached_len<'a>(&self, scope: &Arc<Scope>, rows: impl Into<RowsRef<'a>>) -> usize {
        self.namespaces
            .get(scope)
            .map(|c| c.peek_cached_len(rows))
            .unwrap_or(0)
    }

    /// Takes nothing from a retired model (a request that was still
    /// running on it when it was swapped out), nor less than a page.
    pub fn insert_prefix<'a>(
        &mut self,
        scope: &Arc<Scope>,
        rows: impl Into<RowsRef<'a>>,
        indices: &[u32],
    ) -> SaltedInsert {
        let rows = rows.into();
        let pages = align_down(rows.len(), self.page_size);
        if pages == 0 || self.retired.contains(&scope.model) {
            return SaltedInsert {
                cached_len: 0,
                inserted_len: 0,
            };
        }
        let r = self.tree(scope).insert_prefix(rows, indices);
        SaltedInsert {
            cached_len: r.cached_len,
            inserted_len: r.inserted_len,
        }
    }

    pub fn matched_indices(&mut self, handle: &Handle) -> Vec<u32> {
        self.held(handle).matched_indices(handle.node)
    }

    pub fn lock(&mut self, handle: &Handle) {
        self.held(handle).lock(handle.node);
    }

    /// Returns what the tree gives up with it, one index per token: the
    /// pages of a retired model that this was the last reader of. The
    /// caller releases them, as it does [`Self::evict`]'s.
    #[must_use = "the store still counts these pages as held"]
    pub fn unlock(&mut self, handle: &Handle) -> Vec<u32> {
        self.held(handle).unlock(handle.node);
        if self.retired.contains(&handle.scope.model) {
            self.evict_retired()
        } else {
            Vec::new()
        }
    }

    /// `model` no longer serves. Gives up its pages, one index per token,
    /// but for those a request is reading ([`Self::unlock`]).
    #[must_use = "the store still counts these pages as held"]
    pub fn retire(&mut self, model: u64) -> Vec<u32> {
        self.retired.insert(model);
        self.evict_retired()
    }

    fn evict_retired(&mut self) -> Vec<u32> {
        let mut freed = Vec::new();
        for (scope, cache) in &mut self.namespaces {
            if self.retired.contains(&scope.model) {
                freed.extend(cache.evict(cache.evictable_size()));
            }
        }
        self.drop_empty();
        freed
    }

    /// Forgets the namespaces that hold nothing. A locked node has
    /// tokens, so no [`Handle`] in use names one of them.
    fn drop_empty(&mut self) {
        self.namespaces.retain(|_, cache| cache.total_size() > 0);
        let held = &self.namespaces;
        self.order.retain(|scope| held.contains_key(scope));
    }

    /// Tokens held by nodes no request is reading, across every
    /// namespace. The pages are one pool, so this is the number the
    /// admission arithmetic may spend.
    pub fn evictable_size(&self) -> usize {
        self.namespaces.values().map(|c| c.evictable_size()).sum()
    }

    pub fn protected_size(&self) -> usize {
        self.namespaces.values().map(|c| c.protected_size()).sum()
    }

    pub fn total_size(&self) -> usize {
        self.namespaces.values().map(|c| c.total_size()).sum()
    }

    /// Frees at least `size` tokens, taking from each namespace in
    /// turn.
    ///
    /// Whole nodes only, so the result may exceed `size` -- as
    /// `RadixCache::evict` does, and for the same reason. Asking for
    /// more than [`Self::evictable_size`] returns everything rather
    /// than panicking, because with several trees the caller cannot
    /// check a per-namespace figure it never sees.
    pub fn evict(&mut self, size: usize) -> Vec<u32> {
        let freed = self.evict_in_turn(size);
        self.drop_empty();
        freed
    }

    fn evict_in_turn(&mut self, size: usize) -> Vec<u32> {
        let mut freed = Vec::new();
        if size == 0 || self.order.is_empty() {
            return freed;
        }
        let mut taken = 0usize;
        // Bounded by a whole pass that frees nothing: every namespace
        // is empty of evictable nodes, so there is nothing left to do.
        loop {
            let mut progress = false;
            for _ in 0..self.order.len() {
                let scope = &self.order[self.evict_cursor % self.order.len()];
                self.evict_cursor = self.evict_cursor.wrapping_add(1);
                let cache = self
                    .namespaces
                    .get_mut(scope)
                    .expect("every ordered namespace exists");
                if cache.evictable_size() == 0 {
                    continue;
                }
                // One token is enough to take a whole node, which is
                // the unit eviction really works in.
                let got = cache.evict(1);
                taken += got.len();
                freed.extend(got);
                progress = true;
                if taken >= size {
                    return freed;
                }
            }
            if !progress {
                return freed;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: usize = 4;

    /// One model's namespace for `salt`.
    fn of(salt: Option<u64>) -> Arc<Scope> {
        scope(salt, 1)
    }

    fn scope(salt: Option<u64>, model: u64) -> Arc<Scope> {
        let mut scope = Scope::default();
        scope.salt = salt;
        scope.model = model;
        Arc::new(scope)
    }

    fn ids(n: usize) -> Vec<u32> {
        (0..n as u32).collect()
    }

    /// **The whole point: one caller's prefix is not another's.**
    ///
    /// The same tokens under two salts must MISS each other. A tree
    /// with no namespace answers this with a hit, which is the
    /// disclosure `cache_salt` exists to prevent, and it is invisible
    /// from the answer -- the text is right, it was just computed from
    /// somebody else's pages.
    #[test]
    fn two_salts_cannot_see_each_others_prefixes() {
        let mut cache = SaltedRadix::new(PAGE);
        let tokens = ids(8);
        let pages: Vec<u32> = vec![7; 8];
        cache.insert_prefix(&of(Some(1)), &tokens, &pages);

        assert_eq!(
            cache.match_prefix(&of(Some(1)), &tokens).cached_len,
            8,
            "a caller must match its own prefix"
        );
        assert_eq!(
            cache.match_prefix(&of(Some(2)), &tokens).cached_len,
            0,
            "a different salt was served the first caller's pages"
        );
        assert_eq!(
            cache.match_prefix(&of(None), &tokens).cached_len,
            0,
            "an unsalted request was served a salted caller's pages"
        );
    }

    /// The unsalted namespace is a namespace, not a fallback: a salted
    /// request must not match what an unsalted one published either.
    #[test]
    fn the_shared_namespace_does_not_leak_into_a_salted_one() {
        let mut cache = SaltedRadix::new(PAGE);
        let tokens = ids(8);
        cache.insert_prefix(&of(None), &tokens, &[3; 8]);
        assert_eq!(cache.match_prefix(&of(None), &tokens).cached_len, 8);
        assert_eq!(
            cache.match_prefix(&of(Some(9)), &tokens).cached_len,
            0,
            "a salted caller matched the shared namespace"
        );
    }

    /// A handle names its namespace, so a lock lands where the match
    /// did and the accounting moves with it.
    #[test]
    fn a_lock_protects_the_namespace_it_matched_in() {
        let mut cache = SaltedRadix::new(PAGE);
        let tokens = ids(8);
        cache.insert_prefix(&of(Some(1)), &tokens, &[1; 8]);
        cache.insert_prefix(&of(Some(2)), &tokens, &[2; 8]);
        assert_eq!(cache.evictable_size(), 16, "two namespaces, eight each");

        let m = cache.match_prefix(&of(Some(1)), &tokens);
        let held = m.handle.expect("matched");
        cache.lock(&held);
        assert_eq!(cache.protected_size(), 8, "one namespace's worth is held");
        assert_eq!(cache.evictable_size(), 8, "the other is still evictable");

        assert!(cache.unlock(&held).is_empty(), "the model still serves");
        assert_eq!(cache.protected_size(), 0);
        assert_eq!(cache.evictable_size(), 16);
    }

    /// **The pages are one pool, so eviction reaches every namespace.**
    ///
    /// The failure this catches is a deployment that deadlocks itself:
    /// a busy caller asks for pages, the store is full, and every free
    /// page is held by a tree the evictor never looks in.
    #[test]
    fn eviction_reaches_across_namespaces() {
        let mut cache = SaltedRadix::new(PAGE);
        for salt in 0..4u64 {
            cache.insert_prefix(&of(Some(salt)), &ids(8), &[salt as u32; 8]);
        }
        assert_eq!(cache.evictable_size(), 32);

        let freed = cache.evict(24);
        assert!(
            freed.len() >= 24,
            "eviction stopped inside one namespace: freed {}",
            freed.len()
        );
        // And it really took from more than one, or it freed 24 out of
        // a namespace that only held 8.
        let touched: std::collections::BTreeSet<u32> = freed.into_iter().collect();
        assert!(
            touched.len() > 1,
            "every freed page came from one namespace: {touched:?}"
        );
    }

    /// Asking for more than exists returns what there is rather than
    /// panicking: with several trees the caller checks a total it
    /// cannot attribute to any one of them.
    #[test]
    fn asking_for_more_than_is_held_returns_what_there_is() {
        let mut cache = SaltedRadix::new(PAGE);
        cache.insert_prefix(&of(Some(1)), &ids(8), &[1; 8]);
        let freed = cache.evict(1_000);
        assert_eq!(freed.len(), 8);
        assert_eq!(cache.evictable_size(), 0);
        assert!(cache.evict(1_000).is_empty(), "a second call must not spin");
    }

    /// A namespace nobody has used costs nothing, and using one is
    /// what creates it.
    #[test]
    fn a_namespace_is_created_on_first_use() {
        let mut cache = SaltedRadix::new(PAGE);
        assert_eq!(cache.total_size(), 0);
        assert!(cache.evict(4).is_empty(), "nothing to evict yet");
        cache.insert_prefix(&of(Some(5)), &ids(4), &[0; 4]);
        assert_eq!(cache.total_size(), 4);
    }

    /// **A swapped-out model's pages are given back, and no other's.**
    ///
    /// Sabotage: have `retire` return nothing, or drop the check in
    /// `insert_prefix`; red.
    #[test]
    fn retiring_a_model_frees_its_pages_and_takes_no_more() {
        let mut cache = SaltedRadix::new(PAGE);
        let (old, new) = (scope(None, 1), scope(None, 2));
        cache.insert_prefix(&old, &ids(8), &[1; 8]);
        cache.insert_prefix(&scope(Some(7), 1), &ids(8), &[2; 8]);
        cache.insert_prefix(&new, &ids(8), &[3; 8]);

        let mut freed = cache.retire(1);
        freed.sort_unstable();
        assert_eq!(freed, [[1; 8], [2; 8]].concat(), "every salt of it");
        assert_eq!(cache.cached_len(&new, &ids(8)), 8, "the new model's stay");

        let late = cache.insert_prefix(&old, &ids(8), &[4; 8]);
        assert_eq!((late.cached_len, late.inserted_len), (0, 0));
        assert_eq!(cache.cached_len(&old, &ids(8)), 0);
        assert_eq!(cache.total_size(), 8);
        assert_eq!(cache.order, [new], "its trees are gone too");
    }

    /// Two requests read a retired model's prefix: the first to end gives
    /// back what only it read, the last the rest.
    ///
    /// Sabotage: have `unlock` return nothing; red.
    #[test]
    fn a_retired_models_pages_go_with_their_last_reader() {
        let mut cache = SaltedRadix::new(PAGE);
        let old = scope(None, 1);
        let pages: Vec<u32> = [[1; 4], [2; 4]].concat();
        cache.insert_prefix(&old, &ids(4), &[1; 4]);
        cache.insert_prefix(&old, &ids(8), &pages);
        let long = cache.match_prefix(&old, &ids(8)).handle.unwrap();
        cache.lock(&long);
        let short = cache.match_prefix(&old, &ids(4)).handle.unwrap();
        cache.lock(&short);

        assert!(cache.retire(1).is_empty(), "both pages are being read");
        assert_eq!(cache.unlock(&long), [2; 4], "only the first page is");
        assert_eq!(cache.unlock(&short), [1; 4]);
        assert_eq!((cache.total_size(), cache.order.len()), (0, 0));
    }

    /// A request names its own LoRA scales, so namespaces come and go
    /// with them.
    ///
    /// Sabotage: drop `drop_empty` from `evict`; red.
    #[test]
    fn an_emptied_namespace_is_forgotten() {
        let mut cache = SaltedRadix::new(PAGE);
        for salt in 0..50 {
            cache.insert_prefix(&of(Some(salt)), &ids(4), &[0; 4]);
            assert_eq!(cache.evict(4).len(), 4);
        }
        assert_eq!((cache.order.len(), cache.namespaces.len()), (0, 0));
    }

    /// A client may send a new `cache_salt` or LoRA scale with every
    /// request, and a prompt shorter than a page stores nothing that an
    /// eviction would ever clear.
    ///
    /// Sabotage: have `match_prefix` go through `tree`, or drop the page
    /// check in `insert_prefix`; red.
    #[test]
    fn a_request_that_stores_nothing_leaves_no_namespace() {
        let mut cache = SaltedRadix::new(PAGE);
        for salt in 0..50 {
            let scope = of(Some(salt));
            let found = cache.match_prefix(&scope, &ids(8));
            assert_eq!((found.cached_len, found.handle), (0, None));
            cache.insert_prefix(&scope, &ids(PAGE - 1), &[0; PAGE - 1]);
        }
        assert_eq!((cache.order.len(), cache.namespaces.len()), (0, 0));
    }
}
