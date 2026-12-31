//! The rows a decode loop writes, on whichever store holds them.

use super::*;

/// Which KV representation this request is running on.
///
/// One enum rather than a second `generate`: the decode loop already
/// takes an "advance one token" closure, so paging changes three
/// expressions inside `generate` and nothing else. A parallel function
/// would duplicate the sampling, the stop matching and the usage
/// accounting, which is how the paged DECODER path lost five model
/// features one at a time.
pub(crate) enum Kv {
    Contiguous(Vec<KvCache>),
    Paged(PagedLease),
}

/// Logit rows, and for each position the layer inputs a DFlash draft
/// reads, in the order of its `target_layers`.
pub(super) type TappedRows = (Vec<Vec<f32>>, Vec<Vec<f32>>);

/// How many positions written into `caches` can be undone: by truncation,
/// or for a recurrent target by a checkpoint, which only a sliding window's
/// reserve bounds.
pub(crate) fn undoable(decoder: &Decoder, caches: &[KvCache]) -> usize {
    let recurrent = decoder.config.has_recurrent_layers();
    let limits = caches.iter().map(|c| {
        if recurrent {
            c.rollback_limit_with_checkpoint()
        } else {
            c.rollback_limit()
        }
    });
    limits.min().unwrap_or(usize::MAX)
}

/// Whether a block of `n` positions written into `caches` can be undone.
pub(super) fn can_roll_back(decoder: &Decoder, caches: &[KvCache], n: usize) -> bool {
    undoable(decoder, caches) >= n
}

/// A recurrent target's caches before a verify batch, and the batch: a
/// rejection restores the one and replays the committed head of the
/// other, as llama.cpp's server does
/// (`tools/server/server-context.cpp:4960-4993` at the pin).
pub(crate) struct BlockCheckpoint {
    caches: Vec<frink_core::cache::KvCheckpoint>,
    pub(super) start: usize,
    tokens: Vec<usize>,
}

impl BlockCheckpoint {
    /// Of `caches`, before `tokens` go in at `start`; `None` for a target
    /// whose blocks are undone by truncation.
    pub(crate) fn before(
        decoder: &Decoder,
        caches: &[KvCache],
        tokens: Vec<usize>,
        start: usize,
    ) -> Option<Self> {
        decoder.config.has_recurrent_layers().then(|| Self {
            caches: caches.iter().map(|c| c.checkpoint()).collect(),
            start,
            tokens,
        })
    }

    /// Back to the checkpoint, then the block's tokens before `pos` again.
    /// Returns whether that took a forward. `host_kv` as in
    /// `forward_prompt_batch`: whether the host reads the caches after.
    pub(crate) fn undo(
        &self,
        decoder: &Decoder,
        caches: &mut [KvCache],
        pos: usize,
        host_kv: bool,
    ) -> bool {
        decoder.restore_kv(caches, &self.caches);
        let kept = &self.tokens[..pos - self.start];
        if kept.is_empty() {
            return false;
        }
        if host_kv {
            decoder.forward_batch_last_host_kv(kept, self.start, caches);
        } else {
            decoder.forward_batch_last(kept, self.start, caches);
        }
        true
    }
}

impl Kv {
    /// The longest block [`Self::step_batch`] takes.
    pub(super) fn undoable(&self, decoder: &Decoder) -> usize {
        match self {
            Kv::Contiguous(caches) => undoable(decoder, caches),
            Kv::Paged(lease) if lease.can_roll_back(decoder) => usize::MAX,
            Kv::Paged(_) => 0,
        }
    }

    /// Prefill, returning the last position's logits.
    ///
    /// `host_kv` only reaches the contiguous arm: the paged arm always
    /// needs real host rows, because scattering them into the page
    /// store IS reading them back.
    /// Prefill AND score every prompt position, for
    /// `prompt_logprobs`.
    ///
    /// A separate entry point rather than a flag on [`Self::prefill`],
    /// because the two do measurably different work:
    /// `forward_batch_last` projects the lm_head ONCE, at the final
    /// position, while this projects it at every one. On a 6000-token
    /// prompt that is 6000 vocabulary-wide matmuls instead of one, and
    /// a request that did not ask for prompt logprobs must not pay for
    /// them.
    ///
    /// Served on BOTH stores. The paged arm has rows for every
    /// position because a request that scores its prompt declines the
    /// prefix tree at admission (`PrefixIntent::own_prompt_only`):
    /// adopted positions were computed by another request, so there
    /// would be no rows for them and scoring them would be an
    /// invention. The lease's own assertion is what holds that -- a
    /// lease that adopted anything cannot be scored, and saying so
    /// here rather than reporting holes is the whole argument.
    pub(super) fn prefill_scored(
        &mut self,
        decoder: &Decoder,
        tokens: &[usize],
    ) -> Option<Vec<Vec<f32>>> {
        match self {
            Kv::Contiguous(caches) => Some(decoder.forward_batch(tokens, 0, caches)),
            Kv::Paged(lease) => {
                let block_size = lease.block_size();
                assert_eq!(
                    lease.adopted_positions(block_size),
                    0,
                    "a scored prompt must not adopt a prefix: the adopted positions have no \
                     logit rows, and a hole is not a score"
                );
                decoder
                    .forward_batch_paged(tokens, 0, &mut lease.caches, &lease.store)
                    .ok()
            }
        }
    }

    /// [`Self::prefill`] (or [`Self::prefill_scored`] when `scored`)
    /// that also returns the inputs of `layers` at every prompt
    /// position, for a DFlash draft. Contiguous only: a DFlash draft is
    /// refused beside the paged store at startup, so `None` here is a
    /// drift between the two.
    pub(super) fn prefill_tapped(
        &mut self,
        decoder: &Decoder,
        tokens: &[usize],
        layers: &[usize],
        scored: bool,
    ) -> Option<TappedRows> {
        let Kv::Contiguous(caches) = self else {
            return None;
        };
        if scored {
            let t = decoder
                .forward_batch_with_taps(tokens, 0, caches, layers)
                .ok()?;
            return Some((t.logits, t.features));
        }
        // `FRINK_CHUNKED_PREFILL` chunks as `forward_prompt_batch` does.
        let chunk = chunked_prefill_tokens().unwrap_or(tokens.len().max(1));
        let (mut last, mut features) = (Vec::new(), Vec::with_capacity(tokens.len()));
        let mut pos = 0;
        for part in tokens.chunks(chunk) {
            let (l, f) = decoder
                .forward_batch_last_with_taps(part, pos, caches, layers, false)
                .ok()?;
            last = l;
            features.extend(f);
            pos += part.len();
        }
        Some((vec![last], features))
    }

    /// [`Self::step`] for a DFlash draft: the batch body over one
    /// token, which also hands back that position's layer inputs.
    pub(super) fn step_tapped(
        &mut self,
        decoder: &Decoder,
        token: usize,
        pos: usize,
        layers: &[usize],
    ) -> Option<(Vec<f32>, Vec<Vec<f32>>)> {
        let Kv::Contiguous(caches) = self else {
            return None;
        };
        decoder
            .forward_batch_last_with_taps(&[token], pos, caches, layers, false)
            .ok()
    }

    /// [`Self::step_batch`] that also returns each row's layer inputs.
    pub(super) fn step_batch_tapped(
        &mut self,
        decoder: &Decoder,
        tokens: &[usize],
        pos: usize,
        layers: &[usize],
    ) -> Option<TappedRows> {
        let Kv::Contiguous(caches) = self else {
            return None;
        };
        if !can_roll_back(decoder, caches, tokens.len()) {
            return None;
        }
        let t = decoder
            .forward_batch_with_taps(tokens, pos, caches, layers)
            .ok()?;
        Some((t.logits, t.features))
    }

    pub(super) fn prefill(
        &mut self,
        decoder: &Decoder,
        tokens: &[usize],
        host_kv: bool,
        done: &dyn Fn(usize),
    ) -> Vec<f32> {
        match self {
            Kv::Contiguous(caches) => {
                forward_prompt_batch(decoder, tokens, 0, caches, host_kv, done)
            }
            Kv::Paged(lease) => {
                // Skip whatever the radix tree already computed. Those
                // positions are already in the block table with their
                // KV written, so prefill starts where they end.
                let done = lease.adopted_positions(lease.block_size());
                decoder
                    .forward_batch_last_paged(
                        &tokens[done..],
                        done,
                        &mut lease.caches,
                        &lease.store,
                    )
                    .expect("the whole request's pages were reserved at admission")
            }
        }
    }

    /// One decode step.
    /// Feed a whole block and return one logit row per token, which
    /// is what verifying `k` drafted tokens costs instead of `k`
    /// forwards ([`Decoder::forward_batch`]).
    ///
    /// `None` means this store cannot serve speculation, and the
    /// caller takes the ordinary path rather than guessing. Three
    /// reasons, all real:
    ///
    /// * **Paged, windowed or recurrent.** A paged lease rolls back by
    ///   rewinding each table's length (`PagedKvCache::truncate`): the
    ///   pages stay reserved and the next rows overwrite them, and the
    ///   radix tree only ever publishes committed rows, at the end. Not
    ///   when a sliding window recycles pages, nor for a recurrent
    ///   target, whose paged state has no checkpoint yet
    ///   (`PagedLease::can_roll_back`).
    /// * **Recurrent** (served, not refused). A Mamba-style state is a
    ///   REDUCTION over the whole prefix rather than a row per position,
    ///   so there is nothing to drop: the engine checkpoints it before
    ///   the batch and restores and replays instead
    ///   ([`BlockCheckpoint`]), and only a window bounds the block.
    /// * **Windowed, past the reserve.** A layer that evicts behind its
    ///   sliding window (#61) keeps only `KvWindow::max_rollback`
    ///   positions of headroom for a rejected draft, and a block longer
    ///   than that could be drained before it is rolled back.
    ///   `KvCache::rollback_limit` says how long a block may be.
    ///
    /// The gate is asked BEFORE the forward, about the whole block: a
    /// rollback undoes at most `tokens.len()` positions, so a store whose
    /// limit covers that can undo whatever the verification rejects.
    /// Asking `can_truncate_to(pos)` here instead, as this used to, asks
    /// about a position the store is already at, which every store can
    /// reach, so it passed for the recurrent case it named.
    #[allow(
        dead_code,
        reason = "called by the speculative loop; see sampling_loop::speculate"
    )]
    pub(super) fn step_batch(
        &mut self,
        decoder: &Decoder,
        tokens: &[usize],
        pos: usize,
    ) -> Option<Vec<Vec<f32>>> {
        match self {
            Kv::Contiguous(caches) => {
                // Asked BEFORE the forward, not after: a store that
                // cannot roll back must not be written speculatively
                // in the first place.
                //
                // And only when the host rows ARE the history the batch
                // continues: with Metal attention the KV lives on the
                // device and the host caches stop at the prompt, so a
                // rollback to `pos` would name positions they never
                // held. That store was let through, and every rejected
                // draft on the Metal private path then hit the
                // `truncate` assert. Plain stepping is the answer there.
                if !(caches.iter().all(|c| c.positions() == pos)
                    && can_roll_back(decoder, caches, tokens.len()))
                {
                    return None;
                }
                Some(decoder.forward_batch(tokens, pos, caches))
            }
            Kv::Paged(lease) => {
                if !lease.can_roll_back(decoder) {
                    return None;
                }
                Some(
                    decoder
                        .forward_batch_paged(tokens, pos, &mut lease.caches, &lease.store)
                        .expect(
                            "admission reserved the prompt plus max_tokens, and a draft never \
                             runs past them",
                        ),
                )
            }
        }
    }

    /// Drop every position past `pos`, which is how a rejected draft is
    /// undone. `false` when this store cannot, and the caller must then
    /// never have speculated -- [`Self::step_batch`] is the gate.
    #[allow(
        dead_code,
        reason = "called by the speculative loop; see sampling_loop::speculate"
    )]
    /// Through `Decoder::truncate_kv`, so the Metal arena rewinds with
    /// the host rows: rolling back only the host left the arena longer
    /// than the cache, and the next batch rebuilt it from the host's
    /// placeholder rows.
    /// A recurrent target's checkpoint before `tokens` go in at `start`.
    pub(super) fn checkpoint(
        &self,
        decoder: &Decoder,
        tokens: &[usize],
        start: usize,
    ) -> Option<BlockCheckpoint> {
        match self {
            Kv::Contiguous(caches) => {
                BlockCheckpoint::before(decoder, caches, tokens.to_vec(), start)
            }
            Kv::Paged(_) => None,
        }
    }

    /// [`Self::truncate_to`] for a recurrent target. Whether it took a
    /// forward.
    pub(super) fn undo(&mut self, decoder: &Decoder, block: &BlockCheckpoint, pos: usize) -> bool {
        let Kv::Contiguous(caches) = self else {
            unreachable!("a checkpoint is only taken of a contiguous store");
        };
        block.undo(decoder, caches, pos, false)
    }

    pub(super) fn truncate_to(&mut self, decoder: &Decoder, pos: usize) -> bool {
        match self {
            Kv::Contiguous(caches) => {
                if !caches.iter().all(|c| c.can_truncate_with_device(pos)) {
                    return false;
                }
                decoder.truncate_kv(caches, pos);
                true
            }
            Kv::Paged(lease) => {
                if !lease.can_roll_back(decoder)
                    || !lease.caches.iter().all(|c| c.can_truncate_to(pos))
                {
                    return false;
                }
                for cache in &mut lease.caches {
                    cache.truncate(pos);
                }
                true
            }
        }
    }

    pub(super) fn step(&mut self, decoder: &Decoder, token: usize, pos: usize) -> Vec<f32> {
        match self {
            Kv::Contiguous(caches) => decoder.forward_token(token, pos, caches),
            Kv::Paged(lease) => {
                // Slides the window and installs the page this position
                // writes into, before the forward that writes it. A
                // no-op for a model without a uniform window.
                lease.before_step(lease.at().rows.0);
                decoder
                    .forward_token_paged(token, pos, &mut lease.caches, &lease.store)
                    .expect("admission reserved the prompt plus this request's window bound")
            }
        }
    }

    /// The contiguous caches, when there are any.
    ///
    /// `prefix_cache` stores `Vec<KvCache>` snapshots, so a paged
    /// request has nothing to hand it. That is why the two are refused
    /// together at startup rather than silently producing a cache that
    /// never hits. A paged request shares prefixes through the radix
    /// tree instead (`publish_to_radix`).
    pub(crate) fn contiguous_mut(&mut self) -> Option<&mut Vec<KvCache>> {
        match self {
            Kv::Contiguous(caches) => Some(caches),
            Kv::Paged(_) => None,
        }
    }

    pub(crate) fn into_contiguous(self) -> Option<Vec<KvCache>> {
        match self {
            Kv::Contiguous(caches) => Some(caches),
            Kv::Paged(_) => None,
        }
    }
}
