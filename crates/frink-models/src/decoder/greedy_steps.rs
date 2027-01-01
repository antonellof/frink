//! Steps of a batch whose next tokens the device chooses, launched without
//! waiting for them, so that a step can follow one still running
//! (docs/plans/faster-serving.md, section 2). Metal only, where the whole
//! model from the embedding to the head runs in the batch's command buffer
//! (`frink_metal::attn::launch_greedy_step`).
//!
//! The choice is `crate::sampling`'s greedy one: the first maximum of the
//! head's product. A model that changes its logits after the head is not
//! served: a cap or a scale can round two of them into a tie, and a bias or
//! padding moves the maximum.

use crate::sampling::usable_row::UnusableRow;
use std::collections::VecDeque;
use std::sync::Arc;

use frink_core::cache::KvCache;

use super::Decoder;
#[cfg(feature = "metal")]
use crate::norm::NormOp;

#[cfg(feature = "metal")]
type Step = frink_metal::attn::GreedyStep;
/// No other build launches one.
#[cfg(not(feature = "metal"))]
type Step = std::convert::Infallible;

/// What a step chose, its experts told to whoever watches `decoder`.
#[cfg(feature = "metal")]
fn chosen(decoder: &Decoder) -> impl Fn(Step) -> Result<Vec<Option<usize>>, StepFailed> + '_ {
    |step| match step.wait() {
        Ok(choice) => {
            decoder.observe_routed(choice.routed);
            let ids = choice.tokens.into_iter();
            Ok(ids.map(|id| id.map(|id| id as usize)).collect())
        }
        Err(e) => Err(StepFailed::Device(e.to_string())),
    }
}

#[cfg(not(feature = "metal"))]
fn chosen(_: &Decoder) -> impl Fn(Step) -> Result<Vec<Option<usize>>, StepFailed> {
    |step| match step {}
}

/// Steps launched one after another over the same sequences, each feeding
/// what the one before it chooses.
///
/// It owns the sequences' KV until [`Self::finish`], so nothing else can
/// read or move rows the device is writing.
#[cfg_attr(not(feature = "metal"), allow(dead_code))]
pub struct GreedyRun {
    /// Oldest first. Dropping one waits for the device, and they are dropped
    /// before the KV they write and the weights they read.
    steps: VecDeque<Step>,
    kv: Vec<Vec<KvCache>>,
    /// Where the newest step's tokens are.
    positions: Vec<usize>,
    decoder: Arc<Decoder>,
}

/// Why a step has no row, or none a token can be drawn from.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum StepFailed {
    /// The device did not finish the step. Its tokens and the rows it wrote
    /// are not to be read, nor those of a step launched after it.
    #[error("the batch's decode step failed on the device: {0}")]
    Device(String),
    /// An encoder-decoder's decoder was asked for a token before the encoder
    /// read a prompt ([`crate::Engine::encode_prompt`]), or at a position
    /// that is not the next one.
    #[error(
        "an encoder-decoder's decoder cannot run position {pos}: {why} (`Engine::encode_prompt` \
         takes the prompt, and the decoder's tokens follow in order)"
    )]
    NotEncoded { pos: usize, why: &'static str },
    /// The step ran and its scores cannot be read.
    #[error(transparent)]
    Unusable(#[from] UnusableRow),
}

impl GreedyRun {
    /// Launches the step that feeds what the newest one chooses, which may
    /// still be running. `false`, with nothing launched, where a sequence's
    /// device KV has no room, since it cannot move while a step writes it.
    pub fn launch_next(&mut self) -> bool {
        #[cfg(feature = "metal")]
        {
            let Some(newest) = self.steps.back() else {
                return false;
            };
            if !self.kv.iter().all(|c| Decoder::arena_has_room(c, 1)) {
                return false;
            }
            let positions: Vec<usize> = self.positions.iter().map(|p| p + 1).collect();
            let feed = frink_metal::attn::GreedyFeed::Chosen(newest);
            // SAFETY: this run holds the KV and the decoder, and drops the
            // step before them.
            let step = unsafe { self.decoder.launch_fed(feed, &positions, &mut self.kv) };
            let Some(step) = step else {
                return false;
            };
            self.steps.push_back(step);
            self.positions = positions;
            true
        }
        #[cfg(not(feature = "metal"))]
        false
    }

    /// The token the oldest step chose for each sequence, once the device
    /// has finished it. `None` for a sequence whose scores cannot be read
    /// ([`crate::sampling::usable_row`]): the others' tokens stand, and a
    /// step launched after this one fed it an id nobody chose. Panics when
    /// every step has been waited for.
    pub fn wait_oldest(&mut self) -> Result<Vec<Option<usize>>, StepFailed> {
        let oldest = self.steps.pop_front().map(chosen(&self.decoder));
        oldest.expect("a launched step")
    }

    /// The sequences' KV, once the device has finished every step. It holds
    /// a row for each step launched; [`Decoder::truncate_kv`] takes back the
    /// ones the caller does not want.
    pub fn finish(mut self) -> Vec<Vec<KvCache>> {
        self.steps.clear();
        std::mem::take(&mut self.kv)
    }
}

impl Decoder {
    /// Whether [`Self::launch_greedy`] serves this model, as far as that can
    /// be said before there is a batch.
    pub fn chooses_on_device(&self) -> bool {
        #[cfg(feature = "metal")]
        return self.greedy_ends().is_some();
        #[cfg(not(feature = "metal"))]
        false
    }

    /// Launches one step, `tokens[i]` at `positions[i]` of sequence `i`, and
    /// returns while the device runs it. `Err` gives the KV back as it was,
    /// for a model or a batch the device does not serve.
    pub fn launch_greedy(
        self: &Arc<Self>,
        tokens: &[usize],
        positions: Vec<usize>,
        kv: Vec<Vec<KvCache>>,
    ) -> Result<GreedyRun, Vec<Vec<KvCache>>> {
        assert_eq!(tokens.len(), kv.len(), "one token a sequence");
        assert_eq!(positions.len(), kv.len(), "one position a sequence");
        #[cfg(feature = "metal")]
        {
            let mut run = GreedyRun {
                steps: VecDeque::new(),
                kv,
                positions,
                decoder: Arc::clone(self),
            };
            let ids: Option<Vec<u32>> = tokens
                .iter()
                .map(|&t| u32::try_from(t).ok().filter(|_| t < self.embedding.rows()))
                .collect();
            let step = ids.and_then(|ids| {
                let feed = frink_metal::attn::GreedyFeed::Tokens(&ids);
                // SAFETY: as in `GreedyRun::launch_next`.
                unsafe { self.launch_fed(feed, &run.positions, &mut run.kv) }
            });
            match step {
                Some(step) => {
                    run.steps.push_back(step);
                    Ok(run)
                }
                None => Err(run.finish()),
            }
        }
        #[cfg(not(feature = "metal"))]
        Err(kv)
    }
}

#[cfg(feature = "metal")]
impl Decoder {
    /// The two ends of the model as the step takes them, `None` for one it
    /// does not serve whole.
    fn greedy_ends(
        &self,
    ) -> Option<(
        frink_metal::attn::GreedyEmbedding<'_>,
        frink_metal::attn::GreedyHead<'_>,
    )> {
        let config = &self.config;
        // The gather is `embed_token` for a plain table only.
        let plain_rows = config.embedding_scale.is_none()
            && config.adapter_switch.is_none()
            && !config.skip_stream
            && self.position_embd.is_none()
            && matches!(self.embedding_norm, NormOp::None);
        // Nothing between the head's product and the choice.
        let plain_logits = self.output_bias.is_none()
            && self.output_pad.is_none()
            && config.final_logit_softcap.is_none()
            && config.logit_multiplier.is_none();
        // Streamed experts are pinned until a step has run, by its launch.
        if !plain_rows
            || !plain_logits
            || self.expert_store().is_some()
            || !self.metal_serves_batches()
        {
            return None;
        }
        let table = Self::metal_matvec_launch(&self.embedding)?;
        let kind = frink_metal::embd::EmbdKind::from_fn_name(table.fn_name)?;
        let embedding = frink_metal::attn::GreedyEmbedding {
            kind,
            weights: table.weights,
            row_bytes: table.row_bytes,
        };
        let head = frink_metal::attn::GreedyHead {
            norm_w: self.final_norm.rms_weights()?,
            head: self.output_head.mul_mm_sg_launch()?,
        };
        let fits = self.embedding.cols() == config.hidden_dim
            && self.output_head.cols() == config.hidden_dim
            && self.output_head.rows() <= self.embedding.rows();
        fits.then_some((embedding, head))
    }

    /// Launches one step and counts its rows in `kv`. `None` leaves every
    /// cache as it was.
    ///
    /// # Safety
    ///
    /// Until the step has been waited for or dropped, the caller keeps this
    /// decoder alive and reads and writes none of `kv`'s rows.
    unsafe fn launch_fed(
        &self,
        feed: frink_metal::attn::GreedyFeed<'_>,
        positions: &[usize],
        kv: &mut [Vec<KvCache>],
    ) -> Option<Step> {
        if kv.is_empty() {
            return None;
        }
        let (embedding, head) = self.greedy_ends()?;
        let gelu_ffn = self
            .config
            .model_ffn_act()
            .and_then(frink_moe::GluAct::fused_kernel_gelu_flag)?;
        let lanes: Vec<usize> = (0..kv.len()).collect();
        // Only their number is read: the ids are the feed's.
        let tokens = vec![0; kv.len()];
        self.on_device_lanes(&tokens, positions, &lanes, kv, |device| {
            let windows = self.lane_windows(positions, device)?;
            // The step takes what is in it along.
            let routed = frink_metal::routed_log::RoutedLog::new();
            let layers = self.stack_layers(0, &windows, |_| None, &routed)?;
            let mut parts: Vec<_> = device
                .iter_mut()
                .map(|lane| frink_metal::attn::StackLane {
                    kvs: &mut lane.arena,
                    rows: lane.rows,
                })
                .collect();
            let run = frink_metal::attn::GreedyLayers {
                layers: &layers,
                n_heads: self.config.n_heads,
                rope_layout: self.metal_rope(),
                rms_eps: self.config.rms_norm_eps,
                gelu_ffn,
                score: self.metal_score(),
            };
            // SAFETY: every weight borrowed here is this decoder's, which
            // the caller keeps, as it does the rest.
            let step = unsafe {
                frink_metal::attn::launch_greedy_step(
                    run, &mut parts, positions, embedding, feed, head,
                )
            };
            step.ok()
        })
    }

    /// Whether `caches`' device KV takes `rows` more where it is.
    fn arena_has_room(caches: &[KvCache], rows: usize) -> bool {
        let arena = caches.first().and_then(|c| c.metal_arena.as_ref());
        arena.is_some_and(|arena| {
            arena.len() == caches.len()
                && arena.iter().zip(caches).all(|(m, c)| {
                    Self::arena_mirrors(m, c)
                        && m.seq_len == c.rows()
                        && m.seq_len + rows <= m.capacity()
                })
        })
    }
}
