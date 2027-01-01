//! One latent attention layer's history on the device: its rows, and its
//! indexer's keys.

use super::LatentMetal;
use crate::bind::Dev;
use crate::gpu::MetalError;
use crate::row_store::RowStore;

/// Positions a sequence's stores hold before they first grow.
const FIRST_CAPACITY: usize = 256;

/// The pool gates of an indexer over blocks, and each finished block's key.
pub(super) struct PoolStore {
    pub gates: RowStore,
    pub pooled: RowStore,
    block: usize,
}

/// An indexer's history: each position's normed key, or what the blocks
/// make their keys of.
pub(super) struct IndexStore {
    pub keys: RowStore,
    pub pool: Option<PoolStore>,
}

/// One layer's history on the device.
pub(crate) struct LatentStore {
    /// On a layer with rows of its own.
    pub(super) rows: Option<RowStore>,
    pub(super) index: Option<IndexStore>,
}

impl LatentStore {
    pub(crate) fn new(device: &Dev, a: &LatentMetal<'_>) -> Result<Self, MetalError> {
        let half = |width, rows| RowStore::half(device, width, rows);
        let index = a.indexer.as_ref().map(|ix| {
            let b = ix.blocks();
            let pool = ix.pool.as_ref().map(|p| {
                let blocks = FIRST_CAPACITY.div_ceil(b.block);
                Ok(PoolStore {
                    gates: half(b.dim, FIRST_CAPACITY)?,
                    // Upstream caches one kind of key and makes the other anew.
                    pooled: match &p.projected {
                        None => half(b.dim, blocks)?,
                        Some(_) => RowStore::f32(device, b.dim, blocks)?,
                    },
                    block: b.block,
                })
            });
            Ok(IndexStore {
                keys: half(b.dim, FIRST_CAPACITY)?,
                pool: pool.transpose()?,
            })
        });
        Ok(Self {
            rows: match a.rows {
                None => None,
                Some(_) => Some(half(a.row(), FIRST_CAPACITY)?),
            },
            index: index.transpose()?,
        })
    }

    /// For the second pass of `a`, which has no indexer.
    pub(crate) fn rows_only(device: &Dev, a: &LatentMetal<'_>) -> Result<Self, MetalError> {
        Ok(Self {
            rows: Some(RowStore::half(device, a.row(), FIRST_CAPACITY)?),
            index: None,
        })
    }

    /// Room for `total` positions, `held` of them there.
    pub(crate) fn reserve(
        &mut self,
        device: &Dev,
        total: usize,
        held: usize,
    ) -> Result<(), MetalError> {
        if let Some(rows) = &mut self.rows {
            rows.reserve(device, total, held)?;
        }
        let Some(ix) = &mut self.index else {
            return Ok(());
        };
        ix.keys.reserve(device, total, held)?;
        let Some(p) = &mut ix.pool else {
            return Ok(());
        };
        p.gates.reserve(device, total, held)?;
        p.pooled
            .reserve(device, total.div_ceil(p.block), held / p.block)
    }
}
