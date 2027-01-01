//! What the paged store answers before a request takes pages of it: how
//! much of the prompt it already holds, and whether the prompt could ever
//! fit. Both are asked before an image is encoded, and neither holds a
//! page.

use std::sync::{Arc, Mutex};

use frink_core::cache::PagedStoreExhausted;
use frink_models::mmproj::cursor::CacheRows;
use frink_models::{Ceiling, Decoder, KvShape, PromptKey, Scope};

use super::{
    paged_groups_needed, paged_hold_positions, paged_window_policy, DecodeError, PagedKvConfig,
    PrefixIntent,
};
use crate::policy::anchor::WindowPolicy;
use crate::policy::radix::{rows::Rows, SaltedRadix};

/// How many of `rows` a request adopts of the `matched` ones the tree
/// holds: whole pages, no part of an image, and never the whole prompt.
/// Prefill has to run at least one row to have logits to sample from, so
/// a prompt the tree holds entirely gives its last page up; a partly
/// shared page cannot be written.
pub(super) fn adoptable(rows: &Rows, matched: usize, block_size: usize) -> usize {
    rows.whole_pages(matched.min(rows.len().saturating_sub(1)), block_size)
}

impl PagedKvConfig {
    /// The tree `decoder`'s requests share pages through, or `None` when
    /// they share none: a page group holds K and V rows, and going on from
    /// them without the recurrent state that belongs to them is another
    /// answer (`frink_core::recurrent_state`).
    pub(super) fn tree_for(&self, decoder: &Decoder) -> Option<&Arc<Mutex<SaltedRadix>>> {
        self.radix
            .as_ref()
            .filter(|_| !decoder.config.has_recurrent_layers())
    }

    /// The rows of `key` a request of `intent` would adopt now. A look
    /// only: nothing is locked or kept for it, so by the time it is
    /// admitted there may be fewer ([`DecodeError::PrefixEvicted`]).
    pub(crate) fn stored_rows(
        &self,
        decoder: &Decoder,
        key: &PromptKey,
        intent: PrefixIntent<'_>,
    ) -> CacheRows {
        let Some(radix) = self.tree_for(decoder).filter(|_| intent.adopt) else {
            return CacheRows(0);
        };
        let scope = Arc::new(Scope::of(decoder, intent.lora, intent.salt));
        let rows = Rows::from(key);
        let matched = radix
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .cached_len(&scope, &rows);
        CacheRows(adoptable(&rows, matched, self.store.read(0).block_size()))
    }
}

/// The groups a prompt of `prompt_rows` rows needs beside its own `whole`
/// for `choices` sequences to go on from it: each fork shares the pages
/// the prompt filled and writes the rest of the answer into its own
/// (`PagedLease::fork`).
pub(super) fn fork_groups(
    whole: usize,
    prompt_rows: usize,
    block_size: usize,
    choices: usize,
) -> usize {
    // An empty prompt still runs one token.
    let shared = prompt_rows.max(1) / block_size;
    (choices - 1).saturating_mul(whole.saturating_sub(shared))
}

/// [`fork_groups`] the other way round: the most groups each of `choices`
/// sequences can span in a store of `total`, the prompt's whole pages held
/// once.
fn groups_each(total: usize, prompt_rows: usize, block_size: usize, choices: usize) -> usize {
    let shared = prompt_rows.max(1) / block_size;
    total.saturating_add((choices - 1).saturating_mul(shared)) / choices
}

/// What a refusal by size adds when the request asked for several answers.
pub(crate) fn for_choices(choices: usize) -> String {
    match choices {
        1 => String::new(),
        n => format!(", for {n} answers"),
    }
}

impl From<PagedStoreExhausted> for DecodeError {
    fn from(_: PagedStoreExhausted) -> Self {
        DecodeError::KvPoolExhausted
    }
}

/// The whole paged store, empty: what no request can outgrow.
#[derive(Clone)]
pub(crate) struct PagedRoom {
    block_size: usize,
    total_groups: usize,
    window: Option<WindowPolicy>,
    shape: KvShape,
}

impl PagedRoom {
    pub(crate) fn of(decoder: &Decoder, config: &PagedKvConfig) -> Self {
        // Its own statement: in the literal the guard would live to the
        // end of it, and the lines below lock the layer again.
        let block_size = config.store.read(0).block_size();
        PagedRoom {
            block_size,
            total_groups: config.store.total_groups(),
            window: paged_window_policy(decoder, config),
            shape: KvShape::host(&decoder.config),
        }
    }

    /// The positions each of `choices` answers to a prompt of `prompt` rows
    /// may hold when they share the whole store. A store that slides forks
    /// nothing, so it is not asked.
    pub(crate) fn share(&self, prompt: usize, choices: usize) -> usize {
        groups_each(self.total_groups, prompt, self.block_size, choices) * self.block_size
    }

    /// The refusal of a request that needs more pages than there are, or
    /// `None` when it would fit once enough come back: the paged twin of
    /// `kv_pool::pool_immovable_refusal`, and a 400 for the same reason.
    pub(crate) fn refusal(
        &self,
        prompt: usize,
        max_seq_len: usize,
        choices: usize,
    ) -> Option<DecodeError> {
        let (block_size, total) = (self.block_size, self.total_groups);
        let window = self.window.as_ref();
        let one = paged_groups_needed(max_seq_len, prompt, block_size, window);
        let forks = fork_groups(one, prompt, block_size, choices);
        let needed = one.saturating_add(forks);
        if needed <= total {
            return None;
        }
        let positions = paged_hold_positions(max_seq_len, prompt, block_size, window)
            .saturating_add(forks.saturating_mul(block_size));
        let positions_limit = total * block_size;
        Some(DecodeError::KvBudgetExceeded {
            binding: Ceiling::DeviceMemory.code(),
            estimated_bytes: self.shape.kv_bytes_for_tokens(positions),
            limit_bytes: self.shape.kv_bytes_for_tokens(positions_limit),
            positions,
            positions_limit,
            detail: format!(
                "request needs {needed} paged KV blocks per layer ({positions} token positions \
                 at {block_size} per block{}) but the whole store is {total} \
                 (FRINK_PAGED_KV_BLOCKS); an idle server would refuse it identically",
                for_choices(choices)
            ),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    use std::sync::{mpsc, Arc};
    use std::time::Duration;

    use super::super::tests::{paged_config_with_radix, small_decoder};
    use super::*;

    /// Sizing a request while others take pages must not lock a layer it
    /// has already locked: a writer that queues between the two reads
    /// stops all three for good.
    ///
    /// Sabotage: read `block_size` inside the struct literal in
    /// `PagedRoom::of`, where its guard lives to the end of it; red.
    #[test]
    fn sizing_a_request_never_waits_on_itself() {
        let (done, finished) = mpsc::channel();
        // Not joined on failure: a deadlocked thread cannot be.
        std::thread::spawn(move || {
            let decoder = small_decoder();
            let config = paged_config_with_radix(&decoder, 4, 16, true);
            let stop = Arc::new(AtomicBool::new(false));
            let writers: Vec<_> = (0..2)
                .map(|_| {
                    let (store, stop) = (Arc::clone(&config.store), Arc::clone(&stop));
                    std::thread::spawn(move || {
                        while !stop.load(Relaxed) {
                            if let Some(group) = store.acquire_group() {
                                store.release_group(group);
                            }
                        }
                    })
                })
                .collect();
            for _ in 0..20_000 {
                PagedRoom::of(&decoder, &config);
            }
            stop.store(true, Relaxed);
            for writer in writers {
                writer.join().unwrap();
            }
            done.send(()).unwrap();
        });
        assert!(
            finished.recv_timeout(Duration::from_secs(20)).is_ok(),
            "sizing a request deadlocked with one taking pages"
        );
    }
}
