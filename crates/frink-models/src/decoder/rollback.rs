//! Rolling a sequence's caches back, device mirrors included.

use frink_core::cache::{KvCache, KvCheckpoint};

use super::Decoder;

impl Decoder {
    /// Rolls every layer's cache back to `len` positions, the device
    /// mirrors with it: what a rejected speculative block needs.
    ///
    /// `KvCache::truncate` alone is not enough on Metal, and refuses there
    /// when it would leave placeholders to be read. The prefill
    /// and verify bodies keep K/V in the sequence's Metal arena and
    /// leave the host rows as placeholders
    /// (`advance_host_kv_after_metal_prefill`), so a host cache shorter
    /// than its mirror made the next batch rebuild the mirror FROM the
    /// placeholders, and the target answered from zeroed keys. A Metal
    /// append writes at `seq_len`, so rewinding `seq_len` is the device
    /// truncation. The CUDA mirror needs nothing: it holds a copy of
    /// complete host rows and re-validates against them
    /// (`frink_cuda::prefill::kv_mirror`).
    ///
    /// Rows a decode step left only on the device count: a cut can land
    /// among them.
    pub fn truncate_kv(&self, kv_caches: &mut [KvCache], len: usize) {
        self.cut_with_device(kv_caches, |kv_caches| {
            for cache in kv_caches {
                cache.truncate_with_device(len);
            }
        });
    }

    /// [`Self::truncate_kv`] for a target with recurrent layers: every
    /// cache back to its [`KvCheckpoint`], the recurrent states with
    /// them, and the device mirrors as `truncate_kv` rewinds them. The
    /// recurrent states are restored in place, so a Metal kernel's
    /// no-copy wrap of them stays valid.
    pub fn restore_kv(&self, kv_caches: &mut [KvCache], checkpoints: &[KvCheckpoint]) {
        assert_eq!(
            kv_caches.len(),
            checkpoints.len(),
            "one checkpoint per layer's cache"
        );
        self.cut_with_device(kv_caches, |kv_caches| {
            for (cache, cp) in kv_caches.iter_mut().zip(checkpoints) {
                cache.restore_with_device(cp);
            }
        });
    }

    /// Runs `cut` on the host caches, then shortens the device mirrors to
    /// their rows.
    fn cut_with_device(&self, kv_caches: &mut [KvCache], cut: impl FnOnce(&mut [KvCache])) {
        #[cfg(not(feature = "metal"))]
        cut(kv_caches);
        #[cfg(feature = "metal")]
        {
            Self::with_metal_arena(kv_caches, |kv_caches, arena| {
                Self::count_device_rows(arena, kv_caches, |_, _| true);
                cut(kv_caches);
                for (mkv, cache) in arena.iter_mut().flatten().zip(kv_caches.iter()) {
                    // ROWS: the arena holds rows, and a rollback only
                    // ever shortens them.
                    mkv.seq_len = mkv.seq_len.min(cache.rows());
                    mkv.host_rows_real = mkv.host_rows_real.min(mkv.seq_len);
                }
            });
            self.rewind_metal_hybrid(kv_caches);
        }
    }
}
