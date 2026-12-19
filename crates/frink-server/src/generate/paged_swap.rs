//! What a model swap does to the paged store (`FRINK_PAGED_KV_BLOCKS`).
//!
//! The store is the server's: it is built for the model the server
//! starts with and outlives it. Its prefix tree gives up a swapped-out
//! model's pages ([`PagedKvConfig::retire`]), and a model whose KV rows
//! the store cannot hold is refused before the swap ([`check_swap`]).

use frink_core::cache::PagedKvStore;
use frink_models::Decoder;

use super::{release_tree_pages, PagedKvConfig};

impl PagedKvConfig {
    /// Hands the pages the tree holds for `model` back to the store, but
    /// for those a request still reads: its lease returns them.
    pub(crate) fn retire(&self, model: &Decoder) {
        let Some(radix) = &self.radix else { return };
        let freed = radix
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retire(model.instance());
        release_tree_pages(&self.store, freed);
    }
}

/// Refuses a model the paged store has no room for in some layer: its
/// rows would be of another width or type than the store's, or it has
/// more layers. `target` is `None` for a model that runs on a dedicated
/// engine, which never asks the store.
pub(crate) fn check_swap(
    paged: Option<&PagedKvConfig>,
    target: Option<&Decoder>,
    id: &str,
) -> anyhow::Result<()> {
    let (Some(paged), Some(target)) = (paged, target) else {
        return Ok(());
    };
    let shape = |layer: &PagedKvStore| (layer.k_width(), layer.v_width(), layer.types());
    let held = &paged.store;
    let wanted = target.config.new_paged_kv(held.read(0).block_size(), 0);
    let misfit = (0..wanted.layer_count())
        .find(|&il| il >= held.layer_count() || shape(&wanted.read(il)) != shape(&held.read(il)));
    if let Some(il) = misfit {
        anyhow::bail!(
            "'{id}' cannot use this server's paged KV store (FRINK_PAGED_KV_BLOCKS): it was built \
             for the model the server started with, and layer {il} of '{id}' keeps KV rows of \
             another shape. Start the server with '{id}', or without FRINK_PAGED_KV_BLOCKS"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests;
