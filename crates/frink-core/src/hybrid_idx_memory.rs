//! Hybrid memory class for qwen4exp: attention + recurrent + indexer-key cache.
//!
//! This is the Rust analogue of llama.cpp's `llama_memory_hybrid_idx`, which
//! combines three caches:
//!
//! 1. **Attention cache** (`KvCache`): per-position K and V rows for full-attention layers
//! 2. **Recurrent cache** (`RecurrentState`): conv window and SSM state for GDN layers
//! 3. **Indexer-key cache** (new): per-token indexer keys for QSA block-sparse attention
//!
//! The indexer is a side buffer over the attention cells: same size, padding,
//! streams and slots, so cell `j` is one token in both caches.
//!
//! # QSA (Quantized Sparse Attention)
//!
//! QSA selects which KV cells to attend to via a lightning-indexer-style
//! scoring with pooled keys. The indexer cache holds one key head per layer
//! with a single MQA head of `indexer_head_size` dimensions.
//!
//! The pooled keys persist in the indexer cache across batches. A sequence edit
//! can regroup the pools from some position on, which stales every pooled key
//! at or after it.

use crate::cache::KvCache;
use crate::recurrent_state::RecurrentState;

/// One sequence's indexer state for one layer.
///
/// The indexer cache holds the raw keys (before rotation) and the pooled keys
/// (after mean-pooling over blocks of `kpool` consecutive cells).
#[derive(Debug, Clone, PartialEq)]
pub struct IndexerState {
    /// Raw indexer keys, one per position: `[n_seq][n_pos][indexer_head_size]`
    ///
    /// These are the unrotated keys that the indexer scores against.
    pub raw_keys: Vec<Vec<f32>>,
    /// Pooled keys, one per block of `kpool` consecutive positions: `[n_seq][n_pool][indexer_head_size]`
    ///
    /// The pooled keys are the mean of the raw keys in each block, after
    /// rotation to the first member's position.
    pub pooled_keys: Vec<Vec<f32>>,
    /// Which positions make up which pool: `[n_seq][n_pool][kpool]`
    ///
    /// Each entry is the position of a member of the pool.
    pub pool_positions: Vec<Vec<Vec<usize>>>,
}

impl IndexerState {
    /// A fresh sequence's indexer state: empty, as `build_qsa_sel` zeroes a new sequence's.
    pub fn new(n_pos: usize, indexer_head_size: usize, kpool: usize) -> Self {
        let n_pool = if kpool > 0 { (n_pos + kpool - 1) / kpool } else { 0 };
        let mut pool_positions: Vec<Vec<Vec<usize>>> = Vec::with_capacity(n_pool);
        for _ in 0..n_pool {
            let mut positions = Vec::with_capacity(kpool);
            for _ in 0..kpool {
                positions.push(0usize);
            }
            pool_positions.push(vec![positions]);
        }
        Self {
            raw_keys: vec![vec![0.0; indexer_head_size]; n_pos],
            pooled_keys: vec![vec![0.0; indexer_head_size]; n_pool],
            pool_positions,
        }
    }

    /// Bytes this state holds.
    pub fn bytes(&self) -> usize {
        let raw = self.raw_keys.iter().map(|k| k.len()).sum::<usize>();
        let pooled = self.pooled_keys.iter().map(|k| k.len()).sum::<usize>();
        let positions = self.pool_positions.iter().map(|p| p.len()).sum::<usize>();
        (raw + pooled + positions) * std::mem::size_of::<f32>()
    }
}

/// Hybrid memory for qwen4exp: attention + recurrent + indexer-key cache.
///
/// This is the memory class that qwen4exp needs, which combines:
///
/// - **Attention cache** (`KvCache`): per-position K and V rows for full-attention layers
/// - **Recurrent cache** (`RecurrentState`): conv window and SSM state for GDN layers
/// - **Indexer-key cache** (`IndexerState`): per-token indexer keys for QSA
///
/// The indexer uses the attention cache's slot layout; a separate one can drift from it.
pub struct HybridIdxMemory {
    /// Attention cache: per-position K and V rows
    attn_cache: KvCache,
    /// Recurrent cache: conv window and SSM state per layer
    rec_state: Vec<RecurrentState>,
    /// Indexer-key cache: per-token indexer keys per layer
    idx_state: Vec<IndexerState>,
    /// Number of layers
    n_layers: usize,
    /// Indexer head size (the dimension of each indexer key)
    indexer_head_size: usize,
    /// Pool size (number of consecutive cells per pool)
    kpool: usize,
}

impl HybridIdxMemory {
    /// Create a new hybrid memory for the given configuration.
    ///
    /// # Arguments
    ///
    /// * `n_layers` - Number of layers
    /// * `indexer_head_size` - Dimension of each indexer key
    /// * `kpool` - Pool size (number of consecutive cells per pool)
    /// * `attn_cache` - The attention cache
    /// * `rec_state` - The recurrent state per layer
    /// * `idx_state` - The indexer state per layer
    pub fn new(
        n_layers: usize,
        indexer_head_size: usize,
        kpool: usize,
        attn_cache: KvCache,
        rec_state: Vec<RecurrentState>,
        idx_state: Vec<IndexerState>,
    ) -> Self {
        Self {
            attn_cache,
            rec_state,
            idx_state,
            n_layers,
            indexer_head_size,
            kpool,
        }
    }

    /// Get the attention cache.
    pub fn attn_cache(&self) -> &KvCache {
        &self.attn_cache
    }

    /// Get the recurrent state for a layer.
    pub fn rec_state(&self, layer: usize) -> Option<&RecurrentState> {
        self.rec_state.get(layer)
    }

    /// Get the indexer state for a layer.
    pub fn idx_state(&self, layer: usize) -> Option<&IndexerState> {
        self.idx_state.get(layer)
    }

    /// Get the indexer state for a layer (mutable).
    pub fn idx_state_mut(&mut self, layer: usize) -> Option<&mut IndexerState> {
        self.idx_state.get_mut(layer)
    }

    /// Number of layers.
    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    /// Indexer head size.
    pub fn indexer_head_size(&self) -> usize {
        self.indexer_head_size
    }

    /// Pool size.
    pub fn kpool(&self) -> usize {
        self.kpool
    }

    /// Bytes this memory holds.
    pub fn bytes(&self) -> usize {
        // KvCache doesn't expose a bytes() method, so we estimate based on rows
        let attn = self.attn_cache.rows() * 2 * self.attn_cache.k_width() * 4; // rows * 2 * k_width * 4 bytes per f32
        let rec: usize = self.rec_state.iter().map(|s| s.bytes()).sum();
        let idx: usize = self.idx_state.iter().map(|s| s.bytes()).sum();
        attn + rec + idx
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexer_state_new() {
        let state = IndexerState::new(10, 64, 4);
        assert_eq!(state.raw_keys.len(), 10);
        assert_eq!(state.raw_keys[0].len(), 64);
        assert_eq!(state.pooled_keys.len(), 3); // (10 + 4 - 1) / 4 = 3
        assert_eq!(state.pooled_keys[0].len(), 64);
    }

    #[test]
    fn indexer_state_bytes() {
        let state = IndexerState::new(10, 64, 4);
        assert!(state.bytes() > 0);
    }

    #[test]
    fn hybrid_idx_memory_new() {
        let attn_cache = KvCache::new(64, 64); // n_kv_heads, head_dim
        let rec_state = vec![RecurrentState::zeros(128, 128)];
        let idx_state = vec![IndexerState::new(100, 64, 4)];

        let memory = HybridIdxMemory::new(1, 64, 4, attn_cache, rec_state, idx_state);
        assert_eq!(memory.n_layers(), 1);
        assert_eq!(memory.indexer_head_size(), 64);
        assert_eq!(memory.kpool(), 4);
    }

    #[test]
    fn hybrid_idx_memory_bytes() {
        let attn_cache = KvCache::new(64, 64);
        let rec_state = vec![RecurrentState::zeros(128, 128)];
        let idx_state = vec![IndexerState::new(100, 64, 4)];

        let memory = HybridIdxMemory::new(1, 64, 4, attn_cache, rec_state, idx_state);
        assert!(memory.bytes() > 0);
    }
}
