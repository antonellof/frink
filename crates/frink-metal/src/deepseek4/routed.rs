//! A layer's routed feed-forward in the steps a caller with streamed experts
//! takes, and the batch in more command buffers than one.
//!
//! [`Deepseek4Run::route`] leaves a layer at its router's choice. What the
//! experts give is then added by
//! - [`Deepseek4Run::resident`], every expert being in memory;
//! - [`Deepseek4Run::guess`], before the choice is known: the choice is
//!   looked up among the experts that are held, on the device, and one that
//!   is not counts as nothing. The caller reads the choice after the wait
//!   ([`Deepseek4Run::routes`]) and, had some expert not been held, goes
//!   back ([`Deepseek4Run::rewind`]);
//! - [`Deepseek4Run::products`], [`Deepseek4Run::rows`] and
//!   [`Deepseek4Run::sum`], the choice being known: some experts here, some
//!   computed by the caller, all added in the router's order.
//!
//! Going back is exact. A layer's input is saved before its guess, a
//! history's rows are written again at their own places, and the sequence
//! gets longer only in [`Deepseek4Run::finish`].
//!
//! Every slot a caller names it holds pinned until the next
//! [`Deepseek4Run::settle`], or the run's end.

use objc2_metal::{MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue};

use super::run::own;
use super::Deepseek4Run;
use crate::bind::{At, Dev};
use crate::block_index::encode_take;
use crate::few_row::IdOp;
use crate::gdn_prefill::{encode_glu, slot, Enc};
use crate::gpu::{
    encode_route, encode_routed_products, encode_routed_sum, launch_routed_rows,
    moe_packed_resident, resident_weight_buffer, routed_scratch, shared_metal, MetalError,
    MoePackedQ4, Pass, PlaneSlots, PrefillMoeMetal, Products, Routes,
};
use crate::kernel_timing::SpanClock;
use crate::mem_ranges::MemRanges;
use crate::moe_ids::IdsBinding;
use crate::moe_slot_map::encode_ids_to_held_slots;
#[cfg(doc)]
use crate::moe_slot_map::NO_SLOT;
use crate::scratch_pool::Scratch;
use crate::streams::{MIX, STREAMS};

/// The widest batch a layer of is guessed: its input is saved, and the
/// wider the batch, the likelier an expert that is not held. Up to here
/// every product is f32 too ([`crate::few_row`]).
pub const GUESSED_ROWS: usize = 8;

/// Floats saved in front of one guessed layer of `n` rows of `d`: the
/// streams, their gates, the shared expert's output and the experts' input.
pub(super) fn saved_len(n: usize, d: usize) -> usize {
    n * ((STREAMS + 2) * d + MIX)
}

/// A new command buffer and its encoder.
pub(super) fn open(device: &Dev, layers: usize) -> Result<Enc, MetalError> {
    let queue = &shared_metal()?.queue;
    let cmd = queue.commandBuffer().ok_or(MetalError::CommandFailed)?;
    Ok(Enc {
        encoder: cmd
            .computeCommandEncoder()
            .ok_or(MetalError::CommandFailed)?,
        spans: SpanClock::begin(device, 48 * (layers + 1)),
        cmd,
        residual: Default::default(),
    })
}

/// How a choice names its matrices.
enum Plane {
    /// By the experts' numbers.
    Index,
    /// By the slots in `own::SLOTS`, whose lists the host wrote.
    Slots,
}

/// An [`Enc`] as the routed layer's encoders take it. The encoder is
/// serial, so the hazard tracker has nothing to add.
macro_rules! pass {
    ($run:ident, $mrs:ident) => {
        Pass {
            encoder: &mut $run.enc.encoder,
            spans: &mut $run.enc.spans,
            cmd_buf: &$run.enc.cmd,
            mrs: &mut $mrs,
            device: &$run.device,
        }
    };
}

impl<'d, 'a> Deepseek4Run<'d, 'a> {
    /// Layer `il`'s experts as the model describes them.
    fn moe(&self, il: usize) -> Result<&'d PrefillMoeMetal<'a>, MetalError> {
        let routed = self.model.layers[il].ffn.routed.as_ref();
        let routed = routed.ok_or(MetalError::Unsupported("a layer that routes nothing"))?;
        Ok(&routed.moe)
    }

    /// Entries of a layer's choice, and where layer `il`'s starts.
    fn entries(&self, il: usize) -> Result<(usize, usize), MetalError> {
        let k = self.moe(il)?.top_k;
        Ok((self.n * k, self.n * k * il))
    }

    /// Layer `il`'s feed-forward up to its router's choice: the streams
    /// reduced, the shared expert, and the experts' numbers and weights.
    pub fn route(&mut self, il: usize) {
        let layer = &self.model.layers[il];
        self.guarded(|run| {
            run.read(&layer.hc_ffn)?;
            let (n, d) = (run.n, run.model.n_embd);
            encode_glu(&mut run.enc, &run.device, &layer.ffn, &run.sc, n, d)?;
            let moe = run.moe(il)?;
            let (entries, at) = run.entries(il)?;
            if let crate::gpu::RouteGate::Scored { given: Some(g), .. } = moe.gate {
                if g.len() != entries {
                    return Err(MetalError::Unsupported("experts given for another batch"));
                }
                crate::host_copy::write_at(run.own.buf(own::ROUTES), at * 4, g);
            }
            let router = resident_weight_buffer(&run.device, moe.router.weights)?;
            let scratch = routed_scratch(&run.device, &Products::of(moe, n))?;
            let routes = chosen(&run.own, at);
            let mut mrs = MemRanges::new();
            let mut pass = pass!(run, mrs);
            let (x, logits) = (run.sc.buf(slot::XN), &scratch.router_logits);
            encode_route(&mut pass, moe, &router, None, x, logits, routes, n)
        });
    }

    /// Layer `il`'s experts from their own places in the plane.
    pub fn resident(&mut self, il: usize) {
        self.guarded(|run| {
            run.encode_products(il, Plane::Index)?;
            run.encode_sum(il, false)
        });
    }

    /// Layer `il`'s experts from the slots `slot_of` them, [`NO_SLOT`] for
    /// one that is not held, before the choice is known.
    pub fn guess(&mut self, il: usize, slot_of: &[u32]) {
        self.guarded(|run| {
            run.save(il, false)?;
            let (entries, at) = run.entries(il)?;
            let encoder = run.enc.span("ds4_held")?;
            encode_ids_to_held_slots(
                encoder,
                &run.device,
                chosen(&run.own, at),
                slot_of,
                run.own.buf(own::SLOTS),
                run.own.buf(own::HELD_WEIGHTS),
                entries,
            )?;
            run.encode_products(il, Plane::Slots)?;
            run.encode_sum(il, true)
        });
    }

    /// Every entry's product into the scratch's `expert_out`.
    fn encode_products(&mut self, il: usize, plane: Plane) -> Result<(), MetalError> {
        let (n, at) = (self.n, self.entries(il)?.1);
        let moe = self.moe(il)?;
        let bound = moe_packed_resident(&self.device, &moe.packed)?;
        let scratch = routed_scratch(&self.device, &Products::of(moe, n))?;
        let ids = match plane {
            Plane::Index => chosen(&self.own, at).ids,
            Plane::Slots => IdsBinding::whole(self.own.buf(own::SLOTS)),
        };
        let plane = PlaneSlots {
            ids,
            experts: ids,
            listed: matches!(plane, Plane::Slots),
        };
        let (x, half) = (self.sc.buf(slot::XN), self.sc.buf(slot::XN16));
        let mut mrs = MemRanges::new();
        let mut pass = pass!(self, mrs);
        let of = Products::of(moe, n);
        encode_routed_products(&mut pass, &of, &bound, None, x, half, &scratch, plane, n)
    }

    /// The products by the router's weights, or by those of the experts that
    /// are `held`, beside the shared expert, given to the streams.
    fn encode_sum(&mut self, il: usize, held: bool) -> Result<(), MetalError> {
        let (n, d, at) = (self.n, self.model.n_embd, self.entries(il)?.1);
        let moe = self.moe(il)?;
        let scratch = routed_scratch(&self.device, &Products::of(moe, n))?;
        let weights = match held {
            true => At::of(self.own.buf(own::HELD_WEIGHTS)),
            false => chosen(&self.own, at).weights,
        };
        let experts = self.sc.buf(slot::MOE_OUT);
        let mut mrs = MemRanges::new();
        let of = Products::of(moe, n);
        encode_routed_sum(&mut pass!(self, mrs), &of, &scratch, weights, experts)?;
        let encoder = self.enc.span("ds4_moe_sum")?;
        let out = self.sc.buf(slot::OUT);
        crate::elem::encode_vec_add(encoder, &self.device, out, experts, (n * d) as u32)?;
        self.write()
    }

    /// Copies what layer `il`'s experts are added to to its place among the
    /// saved, or back from there.
    fn save(&mut self, il: usize, back: bool) -> Result<(), MetalError> {
        let (n, d) = (self.n, self.model.n_embd);
        if n > GUESSED_ROWS {
            return Err(MetalError::Unsupported("a guess in a wide batch"));
        }
        let encoder = self.enc.span("ds4_save")?;
        let mut at = il * saved_len(n, d);
        for (buf, len) in [
            (self.own.buf(own::STREAMS), n * STREAMS * d),
            (self.own.buf(own::GATES), n * MIX),
            (self.sc.buf(slot::OUT), n * d),
            (self.sc.buf(slot::XN), n * d),
        ] {
            let saved = At {
                buf: self.own.buf(own::SAVED),
                off: at * 4,
            };
            let (from, to) = match back {
                true => (saved, At::of(buf)),
                false => (At::of(buf), saved),
            };
            encode_take(encoder, &self.device, from, to, len)?;
            at += len;
        }
        Ok(())
    }

    /// The batch as it was after layer `il`'s [`Self::route`], a guess of
    /// that layer and all that followed forgotten.
    pub fn rewind(&mut self, il: usize) {
        self.headed = false;
        self.guarded(|run| run.save(il, true));
    }

    /// The experts layer `il` chose, `[n][top_k]`. After a
    /// [`Self::settle`].
    pub fn routes(&self, il: usize) -> Vec<i32> {
        assert!(self.in_flight.is_empty(), "read before it was written");
        let Ok((entries, at)) = self.entries(il) else {
            return Vec::new();
        };
        crate::host_copy::read_at(self.own.buf(own::ROUTES), at * 4, entries)
    }

    /// The input of layer `il`'s experts, `[n][n_embd]`: a guessed layer's
    /// as it was saved. After a [`Self::settle`].
    pub fn experts_input(&self, il: usize, guessed: bool) -> Vec<f32> {
        assert!(self.in_flight.is_empty(), "read before it was written");
        let (n, d) = (self.n, self.model.n_embd);
        let (buf, at) = match guessed {
            true => (self.own.buf(own::SAVED), (il + 1) * saved_len(n, d) - n * d),
            false => (self.sc.buf(slot::XN), 0),
        };
        crate::host_copy::read_at(buf, at * 4, n * d)
    }

    /// The products of the entries of layer `il`'s choice that have a slot;
    /// the others' rows are the caller's ([`Self::rows`]). Needs one slot at
    /// least, and nothing in flight.
    pub fn products(&mut self, il: usize, slots: &[Option<u32>]) {
        self.guarded(|run| {
            let some = slots.iter().flatten().next();
            let some = *some.ok_or(MetalError::Unsupported("a layer with no expert held"))?;
            if slots.len() != run.entries(il)?.0 || !run.in_flight.is_empty() {
                return Err(MetalError::Unsupported("slots of another batch"));
            }
            let moe = run.moe(il)?;
            let scratch = routed_scratch(&run.device, &Products::of(moe, run.n))?;
            let listed: Vec<i32> = slots.iter().map(|s| s.map_or(-1, |s| s as i32)).collect();
            Products::of(moe, run.n).list(&scratch, &listed);
            let named: Vec<i32> = slots.iter().map(|s| s.unwrap_or(some) as i32).collect();
            crate::host_copy::write(run.own.buf(own::SLOTS), &named);
            run.encode_products(il, Plane::Slots)
        });
    }

    /// Rows of layer `il`'s experts the caller computed, by entry.
    pub fn rows(&mut self, il: usize, rows: &[(usize, Vec<f32>)]) {
        if rows.is_empty() {
            return;
        }
        self.guarded(|run| {
            let (d, entries) = (run.model.n_embd, run.entries(il)?.0);
            if rows.iter().any(|(e, r)| *e >= entries || r.len() != d) {
                return Err(MetalError::Unsupported("an expert's row of another batch"));
            }
            let all: Vec<f32> = rows.iter().flat_map(|(_, r)| r).copied().collect();
            let from = crate::host_copy::upload(&run.device, &all)?;
            let scratch = routed_scratch(&run.device, &Products::of(run.moe(il)?, run.n))?;
            let encoder = run.enc.span("ds4_rows")?;
            for (i, (entry, _)) in rows.iter().enumerate() {
                let to = At::row(&scratch.expert_out, *entry, d);
                encode_take(encoder, &run.device, At::row(&from, i, d), to, d)?;
            }
            Ok(())
        });
    }

    /// Layer `il`'s rows by the router's weights, in its order, into the
    /// streams.
    pub fn sum(&mut self, il: usize) {
        self.guarded(|run| run.encode_sum(il, false));
    }

    /// Row `i` of `x` through the expert in `slots[i]` of `packed`, for layer
    /// `il`, waited for: the products of [`Self::products`], with its
    /// kernels, where the slab does not hold all of the batch's experts at
    /// once. Nothing may be in flight.
    pub fn launch_rows(
        &mut self,
        il: usize,
        x: &[f32],
        packed: &MoePackedQ4<'_>,
        slots: &[i32],
    ) -> Result<Vec<f32>, MetalError> {
        if self.encoded || !self.in_flight.is_empty() {
            return Err(MetalError::Unsupported("experts' rows inside a submission"));
        }
        let (moe, n) = (self.moe(il)?, self.n);
        let op = IdOp {
            tokens: n,
            experts: moe.n_router_experts(),
        };
        let rows = launch_routed_rows(x, slots, packed, moe.act, op)?;
        self.counts.submitted += 1;
        self.counts.waits += 1;
        Ok(rows)
    }

    /// Commits what is encoded; what follows goes into another command
    /// buffer. The device starts on it while the caller works.
    pub fn submit(&mut self) {
        if self.err.is_some() || !self.encoded {
            return;
        }
        self.enc.encoder.endEncoding();
        self.enc.cmd.commit();
        self.counts.submitted += 1;
        self.in_flight.push(self.enc.cmd.clone());
        (self.ended, self.encoded) = (true, false);
    }

    /// Commits what is encoded and waits for all that was. The caller may
    /// let go of its pins after it.
    pub fn settle(&mut self) {
        let clock = crate::timing::SubmitClock::start();
        let committed = std::time::Instant::now();
        let last = self.encoded && self.err.is_none();
        self.submit();
        if last {
            crate::timing::wait_note(&self.enc.cmd, "deepseek4", 16, clock, committed);
            self.counts.waits += 1;
            self.enc.spans.take().finish(&self.enc.cmd, "deepseek4", 4);
        }
        self.wait_out();
    }

    /// Nothing is in flight after this. The newest goes first: the queue runs
    /// them in order, so the ones before it have ended with it, and only a
    /// wait that can block is made and counted.
    pub(super) fn wait_out(&mut self) {
        for cmd in std::mem::take(&mut self.in_flight).into_iter().rev() {
            let ended = [
                MTLCommandBufferStatus::Completed,
                MTLCommandBufferStatus::Error,
            ];
            if !ended.contains(&cmd.status()) {
                crate::dispatch::wait_counted(&cmd);
                self.counts.waits += 1;
            }
            if cmd.status() != MTLCommandBufferStatus::Completed && self.err.is_none() {
                self.err = Some(MetalError::CommandFailed);
            }
        }
    }

    /// Whether a step failed: the rest of the batch encodes nothing.
    pub fn failed(&self) -> bool {
        self.err.is_some()
    }
}

/// Layer's choice that starts at entry `at` of the batch's.
fn chosen(own: &Scratch, at: usize) -> Routes<'_> {
    Routes {
        ids: IdsBinding {
            buf: own.buf(own::ROUTES),
            offset: at * 4,
        },
        weights: At {
            buf: own.buf(own::ROUTE_WEIGHTS),
            off: at * 4,
        },
    }
}
