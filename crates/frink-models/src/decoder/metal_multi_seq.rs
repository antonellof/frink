//! The batched decode step on Metal: one row or more of each of several
//! sequences through the fused stack a prompt runs
//! (`super::metal_prefill`), each sequence attending over its own device
//! KV ([`frink_metal::attn::StackLane`]).
//!
//! All layers or none. A layer left to the host would attend over rows
//! only the device holds, so a batch one layer of which does not qualify
//! runs on the host whole, and the caller brings every sequence's rows
//! down first.

use frink_core::cache::KvCache;
use frink_metal::attn::{MetalKvBuffers, RopePositions, StackLane};

use super::embd_rows::BatchRows;
use super::layer_taps::LayerTaps;
use super::metal_kv::ArenaNeed;
use super::Decoder;

/// One sequence's rows of the batch, `at` its first.
pub(super) struct Lane {
    at: usize,
    pub(super) rows: usize,
    /// The device KV, out of its caches for the step.
    pub(super) arena: Vec<MetalKvBuffers>,
}

/// The rows of each of `n` lanes when every lane has some and they follow
/// one another in the lanes' order.
fn lane_rows(lanes: &[usize], n: usize) -> Option<Vec<usize>> {
    let mut rows = vec![0usize; n];
    for &lane in lanes {
        rows[lane] += 1;
    }
    let in_order = lanes.windows(2).all(|w| w[0] <= w[1]);
    (in_order && !rows.contains(&0)).then_some(rows)
}

impl Decoder {
    /// Whether the model is one [`Self::try_metal_multi_seq`] serves, as
    /// far as that can be said before there is a batch.
    pub(super) fn metal_serves_batches(&self) -> bool {
        super::metal_eligibility::metal_attn_switched_on()
            && self.config.kv_layer_count() == self.layers.len()
            && self
                .layers
                .iter()
                .all(|l| self.layer_supports_metal_stack_attn(l))
            && self.stack_serves_every_layer()
    }

    /// Runs the whole stack for `tokens` on the device and returns the
    /// stream after it, or `None` with every cache as it was.
    pub(super) fn try_metal_multi_seq(
        &self,
        hidden: &[f32],
        tokens: &[usize],
        positions: &[usize],
        lanes: &[usize],
        kv: &mut [Vec<KvCache>],
        taps: &mut LayerTaps,
    ) -> Option<Vec<f32>> {
        self.on_device_lanes(tokens, positions, lanes, kv, |device| {
            self.run_metal_lanes(hidden, positions, device, taps)
        })
    }

    /// Runs `launch` with every sequence's device KV in hand. What it
    /// returns is `Some` when the device has the rows, or will have before
    /// anything later on its queue reads them; the caches count them from
    /// here on. `None` leaves every cache as it was.
    pub(super) fn on_device_lanes<T>(
        &self,
        tokens: &[usize],
        positions: &[usize],
        lanes: &[usize],
        kv: &mut [Vec<KvCache>],
        launch: impl FnOnce(&mut [Lane]) -> Option<T>,
    ) -> Option<T> {
        if !self.metal_serves_batches()
            // A cache that dropped rows behind its window is the host's
            // (`super::kv_window`: no cache drops any while Metal attends).
            || kv.iter().flatten().any(|c| c.rows() != c.positions())
        {
            return None;
        }
        let counts = lane_rows(lanes, kv.len())?;
        let mut device = Vec::with_capacity(kv.len());
        let mut at = 0;
        for (caches, rows) in kv.iter_mut().zip(counts) {
            let batch = BatchRows::Tokens {
                ids: &tokens[at..at + rows],
                start_pos: positions[at],
            };
            match self.whole_stack_arena(&batch, caches) {
                Some(arena) => device.push(Lane { at, rows, arena }),
                None => break,
            }
            at += rows;
        }
        let ready = device.len() == kv.len();
        let out = ready.then(|| launch(&mut device)).flatten();
        for (lane, caches) in device.into_iter().zip(kv.iter_mut()) {
            let Lane {
                rows, mut arena, ..
            } = lane;
            for (m, cache) in arena.iter_mut().zip(caches.iter_mut()) {
                match out {
                    Some(_) => {
                        Self::advance_host_kv_after_metal_prefill(m, cache, rows, false);
                    }
                    // Whatever part of the stack ran is taken back.
                    None => m.seq_len = cache.rows(),
                }
            }
            caches[0].metal_arena = Some(arena);
        }
        out
    }

    /// `caches`' device KV with room for `batch`, when every layer can run
    /// it there. Otherwise the caches keep it.
    fn whole_stack_arena(
        &self,
        batch: &BatchRows<'_>,
        caches: &mut [KvCache],
    ) -> Option<Vec<MetalKvBuffers>> {
        let mut arena = caches[0].metal_arena.take();
        // A decode step of this sequence alone leaves its rows on the
        // device and the host's count behind (`forward_token`). The host
        // counts them here, or it would look like the authority for rows
        // it has never seen.
        for (m, c) in arena.iter().flatten().zip(caches.iter_mut()) {
            if Self::arena_mirrors(m, c) && m.seq_len > c.rows() {
                c.advance_len(m.seq_len - c.rows())
                    .expect("unbounded/planned KvCache growth is infallible");
            }
        }
        let need = ArenaNeed {
            layers: self.layers.len(),
            n_kv_heads: self.config.n_kv_heads,
            head_dim: self.config.head_dim,
            rows: caches[0].rows() + batch.len(),
        };
        Self::ensure_metal_arena(&mut arena, caches, need, |m, c| m.seq_len != c.rows());
        let run =
            self.metal_prefill_dense_stack_run_len(0, batch, batch.len(), caches, arena.as_deref());
        if run == Some(self.layers.len()) {
            return arena;
        }
        caches[0].metal_arena = arena;
        None
    }

    /// Each layer's attention window. `None` where a chunked window gives
    /// one lane another than the next: the launch takes one per layer.
    pub(super) fn lane_windows(
        &self,
        positions: &[usize],
        lanes: &[Lane],
    ) -> Option<Vec<Option<usize>>> {
        let window = |l: usize| -> Option<Option<usize>> {
            let mut each = lanes
                .iter()
                .map(|lane| self.metal_prefill_window(l, positions[lane.at], lane.rows));
            let first = each.next()??;
            each.all(|w| w == Some(first)).then_some(first)
        };
        (0..self.layers.len()).map(window).collect()
    }

    /// The stack, in one command buffer or in one per tapped stretch.
    fn run_metal_lanes(
        &self,
        hidden: &[f32],
        positions: &[usize],
        lanes: &mut [Lane],
        taps: &mut LayerTaps,
    ) -> Option<Vec<f32>> {
        let n_layers = self.layers.len();
        let windows = self.lane_windows(positions, lanes)?;
        let mut hidden = hidden.to_vec();
        let mut l = 0;
        while l < n_layers {
            taps.capture(l, &hidden);
            let end = taps.run_end(l, n_layers);
            let mut parts: Vec<StackLane<'_>> = lanes
                .iter_mut()
                .map(|lane| StackLane {
                    kvs: &mut lane.arena[l..end],
                    rows: lane.rows,
                })
                .collect();
            hidden = self.launch_stack_run(
                l,
                &hidden,
                RopePositions::Rows(positions),
                &windows[l..end],
                &mut parts,
            )?;
            l = end;
        }
        Some(hidden)
    }
}
