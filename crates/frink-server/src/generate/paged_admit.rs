//! What the paged store answers before a request takes pages of it: how
//! much of the prompt it already holds, and whether the prompt could ever
//! fit. Both are asked before an image is encoded, and neither holds a
//! page.

use std::sync::Arc;

use frink_core::cache::PagedStoreExhausted;
use frink_models::mmproj::cursor::CacheRows;
use frink_models::{Ceiling, Decoder, KvShape, PromptKey, Scope};

use super::{
    paged_groups_needed, paged_hold_positions, paged_window_policy, DecodeError, PagedKvConfig,
    PrefixIntent,
};
use crate::policy::anchor::WindowPolicy;
use crate::policy::radix::rows::Rows;

/// How many of `rows` a request adopts of the `matched` ones the tree
/// holds: whole pages, no part of an image, and never the whole prompt.
/// Prefill has to run at least one row to have logits to sample from, so
/// a prompt the tree holds entirely gives its last page up; a partly
/// shared page cannot be written.
pub(super) fn adoptable(rows: &Rows, matched: usize, block_size: usize) -> usize {
    rows.whole_pages(matched.min(rows.len().saturating_sub(1)), block_size)
}

impl PagedKvConfig {
    /// The rows of `key` a request of `intent` would adopt now. A look
    /// only: nothing is locked or kept for it, so by the time it is
    /// admitted there may be fewer ([`DecodeError::PrefixEvicted`]).
    pub(crate) fn stored_rows(
        &self,
        decoder: &Decoder,
        key: &PromptKey,
        intent: PrefixIntent<'_>,
    ) -> CacheRows {
        let Some(radix) = self.radix.as_ref().filter(|_| intent.adopt) else {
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
        PagedRoom {
            block_size: config.store.read(0).block_size(),
            total_groups: config.store.total_groups(),
            window: paged_window_policy(decoder, config),
            shape: KvShape::host(&decoder.config),
        }
    }

    /// The refusal of a request that needs more pages than there are, or
    /// `None` when it would fit once enough come back: the paged twin of
    /// `kv_pool::pool_immovable_refusal`, and a 400 for the same reason.
    pub(crate) fn refusal(&self, prompt: usize, max_seq_len: usize) -> Option<DecodeError> {
        let (block_size, total) = (self.block_size, self.total_groups);
        let window = self.window.as_ref();
        let needed = paged_groups_needed(max_seq_len, prompt, block_size, window);
        if needed <= total {
            return None;
        }
        let positions = paged_hold_positions(max_seq_len, prompt, block_size, window);
        let positions_limit = total * block_size;
        Some(DecodeError::KvBudgetExceeded {
            binding: Ceiling::DeviceMemory.code(),
            estimated_bytes: self.shape.kv_bytes_for_tokens(positions),
            limit_bytes: self.shape.kv_bytes_for_tokens(positions_limit),
            positions,
            positions_limit,
            detail: format!(
                "request needs {needed} paged KV blocks per layer ({positions} token positions \
                 at {block_size} per block) but the whole store is {total} \
                 (FRINK_PAGED_KV_BLOCKS); an idle server would refuse it identically"
            ),
        })
    }
}
