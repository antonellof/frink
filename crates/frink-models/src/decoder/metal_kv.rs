//! The device KV the fused Metal attention reads, and keeping the host
//! KV cache in step with it.
//!
//! # Whose it is
//!
//! The sequence's. Its buffers (the ARENA, one per layer) are held by
//! the sequence's own caches (`KvCache::metal_arena`) and lent to each
//! forward by [`Decoder::with_metal_arena`]. They hold rows nothing else
//! holds: a fused prefill leaves the host placeholders, and a fused
//! decode step pushes nothing to it.
//!
//! They used to hang off the `Decoder`, one set for every sequence it
//! served, behind a mutex held for the whole step. Both halves were
//! wrong once two sequences were alive at a time (#875). A sequence that
//! came back to the arena after another had used it was re-uploaded from
//! its own placeholders, so it attended over zeros, with no threads
//! involved. And a step waiting inside a rayon region under that mutex
//! could be handed another sequence's whole step by the same worker,
//! which then locked the mutex its own thread held.

use frink_core::cache::KvCache;

use super::Decoder;

/// One sequence's device KV as a forward borrows it: `None` until a
/// fused launch needs it, and after a failed one gave it up.
#[cfg(feature = "metal")]
pub(super) type MetalArena = Option<Vec<frink_metal::attn::MetalKvBuffers>>;
/// Nothing, on a build without Metal.
#[cfg(not(feature = "metal"))]
pub(super) type MetalArena = ();

/// What a forward needs of the arena ([`Decoder::ensure_metal_arena`]).
#[cfg(feature = "metal")]
pub(super) struct ArenaNeed {
    pub(super) layers: usize,
    pub(super) n_kv_heads: usize,
    pub(super) head_dim: usize,
    /// Rows every layer must have room for when this forward returns.
    pub(super) rows: usize,
}

#[cfg(feature = "metal")]
impl ArenaNeed {
    /// Rows past this forward's that a build leaves room for, and the
    /// least it allocates.
    const SLACK: usize = 256;
    const FLOOR: usize = 512;

    /// The capacity to build at, in place of one of `outgrown` rows.
    ///
    /// Doubles, up to what the host cache was itself planned for: each
    /// sequence grows its own arena, and a fixed step would copy a long
    /// generation's whole history every 256 tokens.
    fn capacity(&self, outgrown: usize, planned: Option<usize>) -> usize {
        let doubled = outgrown.saturating_mul(2);
        self.rows
            .saturating_add(Self::SLACK)
            .max(Self::FLOOR)
            .max(planned.map_or(doubled, |p| doubled.min(p)))
    }
}

impl Decoder {
    /// Runs `forward` with the sequence's device KV in hand, and gives it
    /// back to the sequence afterwards.
    ///
    /// Lent out rather than borrowed in place because a forward writes
    /// the caches and the arena side by side. The arena is the caller's
    /// `&mut` the whole time, so no other sequence can reach it and there
    /// is no lock to hold across the forward's parallel regions.
    pub(super) fn with_metal_arena<T>(
        kv_caches: &mut [KvCache],
        forward: impl FnOnce(&mut [KvCache], &mut MetalArena) -> T,
    ) -> T {
        #[cfg(feature = "metal")]
        {
            let mut arena = kv_caches.first_mut().and_then(|c| c.metal_arena.take());
            let out = forward(kv_caches, &mut arena);
            if let Some(first) = kv_caches.first_mut() {
                first.metal_arena = arena;
            }
            out
        }
        #[cfg(not(feature = "metal"))]
        forward(kv_caches, &mut ())
    }

    /// Makes `arena` hold `kv_caches`' rows with room for `need.rows`,
    /// building or growing it as needed, and leaves it `None` when the
    /// device has no room (the host bodies then serve the forward).
    ///
    /// `stale` is the caller's own length check: which layers do not hold
    /// the rows its forward continues from. Those are rebuilt from the
    /// host, which is the authority for a layer the device is not ahead
    /// of. A layer that does hold them keeps them: the host may lag after
    /// a fused decode, or hold placeholders after a fused prefill.
    #[cfg(feature = "metal")]
    pub(super) fn ensure_metal_arena(
        arena: &mut MetalArena,
        kv_caches: &mut [KvCache],
        need: ArenaNeed,
        stale: impl Fn(&frink_metal::attn::MetalKvBuffers, &KvCache) -> bool,
    ) {
        let mut outgrown = 0;
        if let Some(v) = arena.as_mut().filter(|v| v.len() == need.layers) {
            let capacity = v.iter().map(|m| m.capacity()).min().unwrap_or(0);
            if capacity >= need.rows && Self::resync_stale_metal_layers(v, kv_caches, stale).is_ok()
            {
                return;
            }
            // Rows only the device holds, before its buffers go.
            for (m, c) in v.iter_mut().zip(kv_caches.iter_mut()) {
                if Self::arena_mirrors(m, c) {
                    Self::catch_up_host_kv_from_metal(m, c);
                }
            }
            outgrown = capacity;
        }
        let planned = kv_caches.first().and_then(KvCache::capacity_positions);
        let cap = need.capacity(outgrown, planned);
        *arena = (0..need.layers)
            .zip(kv_caches.iter())
            .map(|(_, c)| {
                let mut m = frink_metal::attn::MetalKvBuffers::with_capacity(
                    need.n_kv_heads,
                    need.head_dim,
                    cap,
                )?;
                Self::upload_arena_layer(&mut m, c)?;
                Ok(m)
            })
            .collect::<Result<Vec<_>, frink_metal::gpu::MetalError>>()
            .ok();
    }

    /// Gives empty `kv_caches` device rows in f16, room for `rows`,
    /// whatever `-ctk` says: for a graph that keeps no cache, whose
    /// attention reads the text's own K and V cast to f16
    /// ([`Decoder::hidden_rows`]). The forward keeps an arena that fits
    /// ([`Self::ensure_metal_arena`]).
    #[cfg(feature = "metal")]
    pub(super) fn lend_f16_arena(
        &self,
        kv_caches: &mut [KvCache],
        rows: usize,
    ) -> Result<(), String> {
        if !super::metal_eligibility::metal_attn_switched_on() {
            return Ok(());
        }
        let arena = (0..self.layers.len())
            .map(|_| {
                frink_metal::attn::MetalKvBuffers::with_capacity_dtype(
                    self.config.n_kv_heads,
                    self.config.head_dim,
                    rows,
                    frink_metal::attn::MetalKvDtype::F16,
                )
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("no room on the Metal device for the text's K and V: {e}"))?;
        if let Some(first) = kv_caches.first_mut() {
            first.metal_arena = Some(arena);
        }
        Ok(())
    }

    /// Advance the host [`KvCache`] over the positions a Metal prefill
    /// kernel just wrote to the device.
    ///
    /// Two ways to do that, and which one is right depends on whether
    /// anyone will READ the host rows.
    ///
    /// The contiguous path never does: Metal stays authoritative from
    /// prefill through decode, so [`KvCache::advance_on_device`]'s zero fill
    /// is a placeholder that only has to keep `seq_len` in step for the
    /// sync checks, and skipping the download is the whole point.
    ///
    /// The PAGED path does. `forward_batch_last_paged` scatters these
    /// rows into the page store, and a caller that reads placeholders
    /// gets a prompt the model never saw -- which is exactly how paged
    /// KV on Metal came to answer fluent nonsense while paged-on-CPU
    /// and contiguous-on-Metal were each correct. So it asks for the
    /// real rows and pays one download per layer, against a gather and
    /// a scatter it was already paying.
    ///
    /// Done here, per layer, immediately after the launch, rather than
    /// once at the end: the Metal KV buffers are dropped outright when
    /// a later layer's launch fails, and rows nobody downloaded before
    /// that are simply gone.
    #[cfg(feature = "metal")]
    pub(super) fn advance_host_kv_after_metal_prefill(
        mkv: &mut frink_metal::attn::MetalKvBuffers,
        cache: &mut KvCache,
        batch_size: usize,
        host_kv_authoritative: bool,
    ) {
        if host_kv_authoritative {
            Self::catch_up_host_kv_from_metal(mkv, cache);
            debug_assert_eq!(cache.positions(), mkv.seq_len);
        } else {
            cache
                .advance_on_device(batch_size)
                .expect("unbounded/planned KvCache growth is infallible");
        }
    }

    /// The device row a token at RoPE position `pos` takes in `cache`'s
    /// sequence: its slot, `pos` plus the lag an image left
    /// ([`KvCache::position_lag`]; 0 for a text-only sequence). What every
    /// decode check compares a mirror's `seq_len` with, so the token's
    /// row and its position cannot be read off one another.
    #[cfg(feature = "metal")]
    pub(super) fn device_row(pos: usize, cache: &KvCache) -> usize {
        pos + cache.position_lag()
    }

    /// Make the host [`KvCache`] hold, as real values, every row Metal
    /// holds: replace the placeholder rows a Metal prefill advanced it
    /// by ([`Self::advance_host_kv_after_metal_prefill`]) and append the
    /// rows a device-only decode never pushed. A no-op when the host is
    /// caught up, or ahead.
    ///
    /// Placeholders are why this reads `host_rows_real` and not the row
    /// count alone: after a non-authoritative prefill the host has
    /// exactly as many rows as Metal, all zero, and a check on the count
    /// called that caught up. A layer the decode then served on the host
    /// attended over zeros (#630: OLMo, StableLM, Orion, whose LayerNorm
    /// no fused launch bakes, so every decode layer takes the host body).
    #[cfg(feature = "metal")]
    pub(super) fn catch_up_host_kv_from_metal(
        mkv: &mut frink_metal::attn::MetalKvBuffers,
        cache: &mut KvCache,
    ) {
        let rows = cache.rows();
        // The host pushed rows of its own past Metal's: it is the
        // authority for this layer, and the next entry re-uploads it
        // (`resync_stale_metal_layers`).
        if rows > mkv.seq_len {
            return;
        }
        let real = mkv.host_rows_real.min(rows);
        if real == mkv.seq_len {
            return;
        }
        // ROWS, then the POSITION the first placeholder row is:
        // `rewrite_from` takes a position, and a cache that evicted holds
        // fewer rows than it has positions. `real <= rows`, so this cuts
        // the placeholders, and nothing when there are none.
        let n = mkv.seq_len - real;
        cache.rewrite_from(cache.positions() - (rows - real), |cache| {
            Self::push_rows_from_metal(mkv, cache, real, n);
        });
        mkv.host_rows_real = mkv.seq_len;
    }

    /// Append device rows `start..start + n` to the host cache: bit for
    /// bit from an f16 store into an f16 cache, widened otherwise. The
    /// Metal KV holds ONE head width for K and V (`metal_can_serve_model`
    /// refuses split widths).
    #[cfg(feature = "metal")]
    pub(super) fn push_rows_from_metal(
        mkv: &frink_metal::attn::MetalKvBuffers,
        cache: &mut KvCache,
        start: usize,
        n: usize,
    ) {
        use frink_core::kv_store::KvRows;
        let pushed = match mkv.tokens_f16(start, n) {
            Some((k, v)) => cache.push_rows(KvRows::F16(k), KvRows::F16(v), n),
            None => {
                let (k, v) = mkv.tokens_host(start, n);
                cache.push_rows(KvRows::F32(&k), KvRows::F32(&v), n)
            }
        };
        pushed.expect("unbounded/planned KvCache growth is infallible");
    }

    /// Re-upload from the host every layer of the device KV that `stale`
    /// picks, and keep the rest.
    ///
    /// Per layer, because a pass that served some layers on the device
    /// and some on the host leaves them in opposite states: a device
    /// layer's host rows are placeholders or missing, a host layer's
    /// device rows are missing. Rebuilding EVERY layer from the host, as
    /// both entry points did, threw the device layers' real rows away
    /// for the host's placeholders (#630: SmolLM3 and EXAONE-4, whose
    /// unrotated layers take the host body in prefill).
    ///
    /// A layer that mirrors another sequence is stale whatever `stale`
    /// says ([`Self::arena_mirrors`]): every caller's own check is a
    /// length, and a length passes any sequence that has as many rows.
    #[cfg(feature = "metal")]
    pub(super) fn resync_stale_metal_layers(
        metal_kvs: &mut [frink_metal::attn::MetalKvBuffers],
        kv_caches: &[KvCache],
        stale: impl Fn(&frink_metal::attn::MetalKvBuffers, &KvCache) -> bool,
    ) -> Result<(), frink_metal::gpu::MetalError> {
        for (m, c) in metal_kvs.iter_mut().zip(kv_caches) {
            if !Self::arena_mirrors(m, c) || stale(m, c) {
                Self::upload_arena_layer(m, c)?;
            }
        }
        Ok(())
    }

    /// Whether the arena layer `mkv` holds rows of `cache`'s sequence.
    ///
    /// The arena travels with one layer's cache and mirrors every
    /// layer's, so a caller that replaced a cache inside the set (a
    /// restored prefix, a fork) holds an arena that is not that cache's.
    /// A length cannot say so: two sequences with as many rows pass it
    /// for each other (#691's test found that, when the arena was the
    /// decoder's and every sequence used it).
    /// Whether it holds ALL of them is each caller's length check.
    #[cfg(feature = "metal")]
    pub(super) fn arena_mirrors(mkv: &frink_metal::attn::MetalKvBuffers, cache: &KvCache) -> bool {
        mkv.host_owner == Some(cache.identity())
    }

    /// Has each host cache count the rows a fused decode left only on its
    /// device layer, where `goes_on` says the caller goes on from them. A
    /// host that does not count them looks like the authority for a
    /// shorter sequence.
    #[cfg(feature = "metal")]
    pub(super) fn count_device_rows(
        arena: &MetalArena,
        kv_caches: &mut [KvCache],
        goes_on: impl Fn(&frink_metal::attn::MetalKvBuffers, &KvCache) -> bool,
    ) {
        for (m, c) in arena.iter().flatten().zip(kv_caches) {
            if Self::arena_mirrors(m, c) && m.seq_len > c.rows() && goes_on(m, c) {
                c.advance_on_device(m.seq_len - c.rows())
                    .expect("unbounded/planned KvCache growth is infallible");
            }
        }
    }

    /// Fill the arena layer `mkv` from `cache`, the authority for it,
    /// and record whose rows it now holds. The one way rows enter the
    /// arena from the host, so no upload can leave the owner behind.
    #[cfg(feature = "metal")]
    pub(super) fn upload_arena_layer(
        mkv: &mut frink_metal::attn::MetalKvBuffers,
        cache: &KvCache,
    ) -> Result<(), frink_metal::gpu::MetalError> {
        // ROWS: this uploads `cache.k` / `cache.v` themselves, so the
        // count must describe those buffers.
        // `k_rows` refuses a cache with placeholders: uploading them would
        // answer from zeros.
        let (k, v) = (cache.k_rows().to_f32_vec(), cache.v_rows().to_f32_vec());
        mkv.upload_from_host(&k, &v, cache.rows())?;
        mkv.host_owner = Some(cache.identity());
        Ok(())
    }

    /// Whether a fused Metal launch has served this sequence, rather than
    /// the host bodies.
    ///
    /// For tests that switch Metal ON and need to know whether the
    /// switch reached a kernel: a model the eligibility predicates keep
    /// on the host answers `false` forever, and a test asserting logits
    /// alone could not tell that from a launch that happened to agree.
    #[cfg(feature = "metal")]
    pub fn metal_attn_kv_allocated(kv_caches: &[KvCache]) -> bool {
        kv_caches.first().is_some_and(|c| c.metal_arena.is_some())
    }

    /// Pull every layer's Metal-ahead suffix into `kv_caches`, for a
    /// reader of the host rows (the prefix cache, a slot file). A no-op
    /// for a sequence the device never served.
    #[cfg(feature = "metal")]
    pub fn sync_metal_attn_kv_to_host(&self, kv_caches: &mut [KvCache]) {
        assert_eq!(kv_caches.len(), self.config.kv_layer_count());
        Self::with_metal_arena(kv_caches, |kv_caches, arena| {
            for (mkv, cache) in arena.iter_mut().flatten().zip(kv_caches.iter_mut()) {
                if Self::arena_mirrors(mkv, cache) {
                    Self::catch_up_host_kv_from_metal(mkv, cache);
                }
            }
        });
    }

    /// `n` new sequences that go on from where `kv_caches` is.
    ///
    /// Not `kv_caches.to_vec()`: a cache's clone copies its host rows, and
    /// after a fused Metal prefill those are placeholders. Choices 2 to
    /// `n` of one request continued from an all-zero prompt that way.
    pub fn fork_kv(&self, kv_caches: &mut [KvCache], n: usize) -> Vec<Vec<KvCache>> {
        #[cfg(feature = "metal")]
        self.sync_metal_attn_kv_to_host(kv_caches);
        vec![kv_caches.to_vec(); n]
    }

    /// Ends the device's part in a sequence: [`Self::sync_metal_attn_kv_to_host`],
    /// then the buffers freed. For caches that outlive their decode (a
    /// stored prefix) or go on without the fused stacks (the batched
    /// step), which would otherwise hold a second copy of their KV.
    #[cfg(feature = "metal")]
    pub fn retire_metal_attn_kv(&self, kv_caches: &mut [KvCache]) {
        if Self::metal_attn_kv_allocated(kv_caches) {
            self.sync_metal_attn_kv_to_host(kv_caches);
            kv_caches[0].metal_arena = None;
        }
    }
}

#[cfg(all(test, feature = "metal"))]
mod tests {
    use super::*;
    use frink_metal::attn::MetalKvBuffers;

    /// A host cache a Metal prefill advanced with placeholders, then a
    /// device decode left behind, comes back holding EVERY row the
    /// device holds, as real values: the placeholders replaced and the
    /// missing row appended (#630).
    ///
    /// The device here is filled by `upload_from_host` and then told
    /// the host holds none of it, which is the state a prefill kernel
    /// leaves: it writes the device and nothing on the host.
    #[test]
    #[ignore = "needs a real Metal GPU"]
    fn catching_up_replaces_the_placeholders_a_metal_prefill_left() {
        let (n_kv_heads, head_dim, rows) = (1usize, 32usize, 4usize);
        let width = n_kv_heads * head_dim;
        // f16-exact values, so the device's store returns them unchanged.
        let k: Vec<f32> = (0..rows * width)
            .map(|i| (i % 64) as f32 * 0.25 + 1.0)
            .collect();
        let v: Vec<f32> = k.iter().map(|x| -x).collect();
        let mut mkv = MetalKvBuffers::with_capacity(n_kv_heads, head_dim, 8).expect("kv");
        mkv.upload_from_host(&k, &v, rows).expect("upload");
        mkv.host_rows_real = 0;

        let mut cache = KvCache::new(n_kv_heads, head_dim);
        // The prefill's placeholders, one row short of the device: the
        // last row is the decode step the host never saw.
        cache.advance_on_device(rows - 1).expect("unbounded");
        assert_eq!(cache.rows(), rows - 1);

        Decoder::catch_up_host_kv_from_metal(&mut mkv, &mut cache);

        assert_eq!((cache.rows(), cache.positions()), (rows, rows));
        assert_eq!(cache.k_rows().to_f32_vec(), k, "K rows are the device's");
        assert_eq!(cache.v_rows().to_f32_vec(), v, "V rows are the device's");
        assert_eq!(mkv.host_rows_real, rows);

        // Caught up, it is a no-op: a host row pushed past the device's
        // is the host's own and stays.
        let own = vec![7.0f32; width];
        cache.push(&own, &own).expect("unbounded");
        Decoder::catch_up_host_kv_from_metal(&mut mkv, &mut cache);
        assert_eq!(cache.rows(), rows + 1);
        assert_eq!(cache.k_rows().to_f32_vec()[rows * width..], own[..]);
    }

    /// Device rows into a host cache: an f16 store copies its bits into
    /// an f16 cache, and every pairing of store and cache ends with the
    /// rows `n` row-by-row pushes of the widened download would leave.
    /// Values off the f16 grid, so a second rounding would show.
    #[test]
    #[ignore = "needs a real Metal GPU"]
    fn device_rows_reach_the_host_as_pushing_the_download_would() {
        use frink_core::kv_store::KvDtype;
        use frink_metal::kv_wire::MetalKvDtype;
        let (n_kv_heads, head_dim, rows) = (2usize, 32usize, 5usize);
        let width = n_kv_heads * head_dim;
        let k: Vec<f32> = (0..rows * width)
            .map(|i| (i as f32 * 0.0137).sin())
            .collect();
        let v: Vec<f32> = k.iter().map(|x| 1.0 / (1.5 + x)).collect();
        for store in [MetalKvDtype::F16, MetalKvDtype::Q8_0] {
            let mut mkv =
                MetalKvBuffers::with_capacity_dtype(n_kv_heads, head_dim, 8, store).expect("kv");
            mkv.upload_from_host(&k, &v, rows).expect("upload");
            assert_eq!(mkv.tokens_f16(1, 3).is_some(), store == MetalKvDtype::F16);
            let (kd, vd) = mkv.tokens_host(1, 3);
            for dtype in [KvDtype::F32, KvDtype::F16] {
                let mut want = KvCache::new(n_kv_heads, head_dim).with_dtype(dtype);
                for (kr, vr) in kd.chunks_exact(width).zip(vd.chunks_exact(width)) {
                    want.push(kr, vr).expect("unbounded");
                }
                let mut got = KvCache::new(n_kv_heads, head_dim).with_dtype(dtype);
                Decoder::push_rows_from_metal(&mkv, &mut got, 1, 3);
                let case = format!("{store:?} store, {dtype:?} cache");
                assert_eq!(
                    got.k_rows().to_f32_vec(),
                    want.k_rows().to_f32_vec(),
                    "{case}"
                );
                assert_eq!(
                    got.v_rows().to_f32_vec(),
                    want.v_rows().to_f32_vec(),
                    "{case}"
                );
                assert_eq!(got.types(), want.types(), "{case}");
                assert_eq!(got.positions(), 3, "{case}");
            }
        }
    }
}
