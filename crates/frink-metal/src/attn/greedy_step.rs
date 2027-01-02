//! One greedy token for each of several sequences, chosen on the device:
//! the embedding gather, the layers, the final norm, the head and the
//! argmax in one command buffer, committed and not waited for.
//!
//! A step may read its token ids from the step before it, so it can be
//! launched while that one runs. Metal starts the command buffers of one
//! queue in the order they are committed and, for tracked buffers (every
//! one here), holds a pass back until the passes that write what it reads
//! are done. So the later step sees the earlier one's ids and KV rows.
//!
//! What keeps a running step's memory alive: `commandBuffer` retains every
//! buffer bound to it until it completes. Weights are wrapped without a
//! copy, so their owner has to outlive the step; [`GreedyStep`]'s `Drop`
//! waits, and [`launch_greedy_step`] is `unsafe` for the rest.
//!
//! The CPU writes none of these buffers after the commit. The scratch
//! planes are this module's own for that reason: the prefill stack's are
//! filled from the host.

use super::*;
use crate::argmax::Choices;
use crate::embd::EmbdKind;
use crate::gpu::{with_moe_prefill_scratch, MoePrefillScratch};
use crate::kernel_timing::SpanClock;
use crate::routed_log::{Pending, Routed};
use crate::timing::SubmitClock;
use objc2_metal::MTLCommandBufferStatus;
use std::time::Instant;

/// The token embedding, as the gather reads it.
#[derive(Clone, Copy)]
pub struct GreedyEmbedding<'a> {
    pub kind: EmbdKind,
    pub weights: &'a [u8],
    pub row_bytes: usize,
}

/// What follows the last layer. Nothing but the argmax reads the product,
/// so a model whose logits are changed after it is not served here.
#[derive(Clone, Copy)]
pub struct GreedyHead<'a> {
    pub norm_w: &'a Arc<[f32]>,
    pub head: MulMmSgLaunch<'a>,
}

/// The tokens a step feeds, one a row.
#[derive(Clone, Copy)]
pub enum GreedyFeed<'a> {
    Tokens(&'a [u32]),
    /// What an earlier step chooses, row for row. It may still be running.
    Chosen(&'a GreedyStep),
}

/// The layers of a step, as [`launch_prefill_dense_stack`] takes them.
#[derive(Clone, Copy)]
pub struct GreedyLayers<'a> {
    pub layers: &'a [PrefillDenseLayerMetal<'a>],
    pub n_heads: usize,
    pub rope_layout: MetalRope,
    pub rms_eps: f32,
    pub gelu_ffn: bool,
    pub score: Score,
}

/// What a step chose.
pub struct GreedyChoice {
    /// A token a row, `None` for one whose scores hold a NaN or +infinity,
    /// or nothing finite.
    pub tokens: Vec<Option<u32>>,
    /// The experts of each layer that was to report them.
    pub routed: Vec<Routed>,
}

/// A launched step. Dropping it waits for the device.
pub struct GreedyStep {
    cmd_buf: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    ids: Choices,
    rows: usize,
    routed: Vec<Pending>,
    spans: Option<SpanClock>,
    clock: Option<SubmitClock>,
    committed: Instant,
}

// SAFETY: the command buffer is committed, and waiting for it and reading
// its status are allowed on any thread. The ids and the routed experts are
// read by the CPU only after that wait, through `&mut self`.
unsafe impl Send for GreedyStep {}

impl GreedyStep {
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The token chosen for each row and the experts used for it, once the
    /// device has finished.
    pub fn wait(mut self) -> Result<GreedyChoice, MetalError> {
        self.finish();
        if self.cmd_buf.status() != MTLCommandBufferStatus::Completed {
            let why = self
                .cmd_buf
                .error()
                .map_or_else(String::new, |e| e.localizedDescription().to_string());
            return Err(MetalError::NotCompleted(why));
        }
        Ok(GreedyChoice {
            tokens: self.ids.read(self.rows),
            routed: self.routed.iter().map(Pending::read).collect(),
        })
    }

    fn finish(&mut self) {
        let Some(clock) = self.clock.take() else {
            return;
        };
        let tag = "greedy-step";
        crate::timing::wait_note(&self.cmd_buf, tag, 1, clock, self.committed);
        if let Some(spans) = self.spans.take() {
            spans.finish(&self.cmd_buf, tag, 1);
        }
    }
}

impl Drop for GreedyStep {
    fn drop(&mut self) {
        self.finish();
    }
}

/// Planes only the device reads and writes. Steps share them: the queue
/// runs their passes in order.
struct StepScratch {
    stack: PrefillScratch,
    logits: Retained<ProtocolObject<dyn MTLBuffer>>,
    logits_cap: usize,
    moe: Option<MoePrefillScratch>,
}

// SAFETY: behind STEP_SCRATCH; one encode at a time, and no CPU access to
// the contents.
unsafe impl Send for StepScratch {}

static STEP_SCRATCH: Mutex<Option<StepScratch>> = Mutex::new(None);

/// Launches one step of the batch and returns without waiting. The lanes'
/// KV counts the step's rows from here on. On `Err` nothing was committed
/// and every lane is as it was.
///
/// # Safety
///
/// Until the returned step has been waited for or dropped, and for good if it
/// is leaked:
///
/// * the weights `run`, `embedding` and `head` borrow stay where they are,
///   unwritten. The borrow checker ends those borrows here, and the device
///   reads them after;
/// * the CPU neither reads nor writes the contents of the lanes' KV. Their
///   memory itself is the command buffer's to keep.
pub unsafe fn launch_greedy_step(
    run: GreedyLayers<'_>,
    lanes: &mut [StackLane<'_>],
    positions: &[usize],
    embedding: GreedyEmbedding<'_>,
    feed: GreedyFeed<'_>,
    head: GreedyHead<'_>,
) -> Result<GreedyStep, MetalError> {
    let batch = positions.len();
    let run = StackRun {
        layers: run.layers,
        n_heads: run.n_heads,
        batch,
        skipped: 0,
        keep_last: false,
        rope_layout: run.rope_layout,
        rms_eps: run.rms_eps,
        gelu_ffn: run.gelu_ffn,
        score: run.score,
        ple: None,
        streams: None,
    };
    let positions = RopePositions::Rows(positions);
    let caps = run.check(lanes, &positions)?;
    let hidden = run.hidden_dim();
    let vocab = head.head.rows;
    assert_eq!(head.norm_w.len(), hidden);
    assert_eq!(head.head.cols(), hidden);
    let embedded = embedding.weights.len() / embedding.row_bytes;
    assert!(vocab <= embedded, "every id the head names has a row");

    let shared = shared_metal()?;
    let device = &shared.device;
    let fed = match feed {
        GreedyFeed::Tokens(ids) => {
            assert_eq!(ids.len(), batch, "a token a row");
            assert!(ids.iter().all(|&id| (id as usize) < embedded));
            crate::moe_slot_map::upload_u32(device, ids)?
        }
        GreedyFeed::Chosen(step) => {
            assert_eq!(step.rows, batch, "a token a row");
            step.ids.buffer().clone()
        }
    };
    let ids = Choices::alloc(device, batch)?;
    let positions = run.prepare(device, lanes[0].kvs, positions)?;

    let mut guard = STEP_SCRATCH.lock().unwrap_or_else(|p| p.into_inner());
    // One replaced while a step runs is kept by that step's command buffer.
    let fits = |s: &StepScratch| s.stack.fits(&caps) && s.logits_cap >= batch * vocab;
    if !guard.as_ref().is_some_and(fits) {
        *guard = Some(StepScratch {
            stack: PrefillScratch::alloc(device, &caps)?,
            logits: alloc_f32_buffer(device, batch * vocab)?,
            logits_cap: batch * vocab,
            moe: None,
        });
    }
    let StepScratch {
        stack, logits, moe, ..
    } = guard.as_mut().expect("allocated above");

    let clock = SubmitClock::start();
    let cmd_buf = shared
        .queue
        .commandBuffer()
        .ok_or(MetalError::CommandFailed)?;
    let mut encoder = compute_encoder_concurrent(&cmd_buf)?;
    let mut mrs = MemRanges::new();
    let mut spans = SpanClock::begin(device, 24 * run.layers.len() + 6);
    let encoded = (|| {
        spans.span(&cmd_buf, &mut encoder, "embd_gather")?;
        let w = resident_weight_buffer(device, embedding.weights)?;
        mrs.begin_op(&encoder, &[&fed], &[&stack.h]);
        encode_get_rows(
            &encoder,
            device,
            embedding.kind,
            &w,
            &stack.h,
            embedding.row_bytes as u32,
            hidden as u32,
            RowIds::Buffer(&fed, batch),
        )?;
        mrs.end_op(&[&fed], &[&stack.h]);

        with_moe_prefill_scratch(moe, || {
            run.encode_layers(
                &mut encoder,
                &mut spans,
                &cmd_buf,
                &mut mrs,
                device,
                stack,
                lanes,
                &positions,
                None,
                None,
            )
        })?;

        // The head's product takes the kernel the host's launch of it does.
        let act = run.act_plane(stack);
        spans.span(&cmd_buf, &mut encoder, "final_norm")?;
        let norm_w = resident_f32_shared(device, head.norm_w)?;
        mrs.begin_op(&encoder, &[&stack.h], &[act.buf]);
        act.rms_norm(
            &encoder,
            device,
            &stack.h,
            &norm_w.buffer,
            hidden,
            run.rms_eps,
        )?;
        mrs.end_op(&[&stack.h], &[act.buf]);

        spans.span(&cmd_buf, &mut encoder, "lm_head")?;
        let head_w = resident_weight_buffer(device, head.head.weights)?;
        mrs.begin_op(&encoder, &[act.buf], &[logits]);
        act.matmul(&encoder, device, &head.head, &head_w, act.buf, logits)?;
        mrs.end_op(&[act.buf], &[logits]);

        spans.span(&cmd_buf, &mut encoder, "argmax")?;
        mrs.begin_op(&encoder, &[logits], &[ids.buffer()]);
        encode_argmax(&encoder, device, logits, &ids, vocab, batch)?;
        mrs.end_op(&[logits], &[ids.buffer()]);
        Ok(())
    })();
    // An encoder must be ended before it is let go, committed or not.
    encoder.endEncoding();
    encoded?;
    // The step's from here on: the caller's log may go before it finishes.
    let routed = run.layers.iter().filter_map(|l| match &l.ffn {
        PrefillFfnMetal::Moe(moe) => moe.report,
        PrefillFfnMetal::Dense { .. } => None,
    });
    let routed = routed.flat_map(|slot| slot.take_log()).collect();
    let committed = Instant::now();
    cmd_buf.commit();
    for lane in lanes.iter_mut() {
        lane.advance();
    }
    Ok(GreedyStep {
        cmd_buf,
        ids,
        rows: batch,
        routed,
        spans: Some(spans),
        clock: Some(clock),
        committed,
    })
}
