//! A batch on the device whose experts are not all in memory: the walk's
//! executor that asks the expert store what the slab holds.
//!
//! A layer's experts are known when the device has run its router, and
//! learning them costs a wait. So the run goes ahead of what it knows
//! ([`Batch::ffn`]): it pins what the slab holds of the layer, encodes the
//! experts through the slots of those, and goes on to the next layer. After
//! the wait ([`Batch::settle`]) it reads what was chosen. A layer whose
//! experts were all held is as it should be. From the first that is not, the
//! batch is encoded again, with the layer's own input, which was saved, and
//! the experts it lacked ([`Batch::few`]):
//! - the device multiplies those in the slab;
//! - meanwhile the others are read, and the CPU multiplies them where they
//!   were read to, which spares a second wait;
//! - the device adds all of them in the router's order.
//!
//! What the layers after it chose, with one expert missing before them, is a
//! prediction: those experts are read ahead and waited for before the layer
//! is guessed again. The experts of a hash-routed layer are known from the
//! tokens and are read from the start of the batch.
//!
//! How many layers are guessed before a wait follows what the last guesses
//! came to: twice as many as were right in a row, and one at least. That
//! bounds the layers encoded in vain and changes no answer.
//!
//! A batch wider than [`GUESSED_ROWS`] is never guessed. It stops after every
//! streamed layer's router and brings the experts in lots ([`Batch::wide`]),
//! which a slab of one slot serves too. Its products are the device's alone
//! ([`Spare`]): there the GEMM rounds to half, and the CPU's would be others.
//!
//! No launch names an expert that is not pinned: the pins are let go after a
//! wait, or with the run, which waits.

use std::collections::BTreeMap;

use frink_core::expert_slab::{MetalSlotSlab, SlotMemory};
use frink_core::expert_slots::SlotDevice;
use frink_core::expert_store::{
    Admission, ExpertKey, ExpertLease, ExpertStore, Prefetch, SlabView,
};
use frink_metal::deepseek4::{Deepseek4Run, GUESSED_ROWS};
use frink_metal::gpu::MoePackedQ4;
use frink_metal::moe_slot_map::NO_SLOT;

use super::graph::BatchExec;
use super::moe::Moe;
use super::Deepseek4Engine;
use crate::decoder::{distinct, ExpertBacking, MoeWeights};
use crate::loader::GgufExpertSource;
use crate::routed_batch::run_expert_f32;

/// Experts read and pinned at a time for a wide batch, which bounds the
/// bytes on their way to the slab.
const LOT: usize = 32;

/// Layers whose experts are read ahead behind a miss. The next guesses go
/// about as far, and what is read waits outside the slab.
const EXPECTED_LAYERS: usize = 4;

/// What the device runs of an engine came to, in counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceCounts {
    pub batches: u64,
    /// Command buffers, and the waits for them.
    pub submitted: u64,
    pub waits: u64,
    /// Layers whose experts were taken before the router's choice was read,
    /// those of them where one was not held, and those encoded after such a
    /// one for nothing.
    pub guessed: u64,
    pub missed: u64,
    pub in_vain: u64,
    /// Products of a streamed expert with a token's row, by who computed it.
    pub gpu_products: u64,
    pub cpu_products: u64,
}

impl DeviceCounts {
    pub(super) fn add(&mut self, o: &Self) {
        for (a, b) in [
            (&mut self.batches, o.batches),
            (&mut self.submitted, o.submitted),
            (&mut self.waits, o.waits),
            (&mut self.guessed, o.guessed),
            (&mut self.missed, o.missed),
            (&mut self.in_vain, o.in_vain),
            (&mut self.gpu_products, o.gpu_products),
            (&mut self.cpu_products, o.cpu_products),
        ] {
            *a += b;
        }
    }
}

type Store = ExpertStore<GgufExpertSource>;

/// A layer taken ahead of its router's choice.
struct Guess {
    il: usize,
    held: Vec<bool>,
    /// The tokens name its experts.
    known: bool,
}

/// Experts a layer is expected to choose, and their reads.
struct Expected<'e> {
    eids: Vec<usize>,
    _reads: Prefetch<'e, GgufExpertSource>,
}

/// One batch. `run` is first: it waits when it is dropped, and the pins go
/// after it.
pub(super) struct Batch<'e, 'd, 'a> {
    run: Deepseek4Run<'d, 'a>,
    engine: &'e Deepseek4Engine,
    n: usize,
    /// Guesses before a wait; the sequence keeps it.
    depth: &'e mut usize,
    guesses: Vec<Guess>,
    /// The layer the run stopped at, its choice not used yet.
    open: Option<usize>,
    pins: Vec<ExpertLease>,
    /// By layer.
    expected: Vec<Option<Expected<'e>>>,
    /// Experts read for a guess that have no slot, `(layer, expert)`.
    spare: Vec<((usize, usize), ExpertLease)>,
    counts: DeviceCounts,
    err: Option<String>,
}

/// The store of a streamed layer.
fn store_of(moe: &Moe) -> Option<&Store> {
    match &moe.routed.experts {
        ExpertBacking::Stored { store, .. } => Some(store),
        ExpertBacking::Resident(_) => None,
    }
}

fn key(il: usize, e: usize) -> ExpertKey {
    ExpertKey {
        layer: il as u32,
        expert: e as u32,
    }
}

/// Which entries of a choice name each expert.
fn entries_by_expert(ids: &[usize]) -> BTreeMap<usize, Vec<usize>> {
    let mut by: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (entry, &e) in ids.iter().enumerate() {
        by.entry(e).or_default().push(entry);
    }
    by
}

/// How many layers to guess next, `right` of the last ones having been right
/// in a row and then, where `missed`, one not.
fn next_depth(depth: usize, right: usize, missed: bool, n_layer: usize) -> usize {
    let twice = (2 * right).clamp(1, n_layer.max(1));
    match missed {
        true => twice,
        false => depth.max(twice),
    }
}

impl<'e, 'd, 'a> Batch<'e, 'd, 'a> {
    /// `hashed` the batch's experts where the tokens name them, by layer.
    pub(super) fn new(
        run: Deepseek4Run<'d, 'a>,
        engine: &'e Deepseek4Engine,
        n: usize,
        hashed: &[Option<Vec<i32>>],
        depth: &'e mut usize,
    ) -> Self {
        let mut expected: Vec<Option<Expected<'e>>> = Vec::new();
        let mut begun = false;
        for (il, (l, ids)) in engine.weights.layers.iter().zip(hashed).enumerate() {
            let (Some(store), Some(ids)) = (store_of(&l.moe), ids) else {
                expected.push(None);
                continue;
            };
            let mut eids = distinct(ids);
            if n > GUESSED_ROWS {
                eids.truncate(if begun { 0 } else { LOT });
            }
            begun = true;
            let keys: Vec<ExpertKey> = eids.iter().map(|&e| key(il, e)).collect();
            let _reads = store.prefetch(&keys);
            expected.push(Some(Expected { eids, _reads }));
        }
        *depth = (*depth).max(1);
        Self {
            run,
            engine,
            n,
            depth,
            guesses: Vec::new(),
            open: None,
            pins: Vec::new(),
            expected,
            spare: Vec::new(),
            counts: DeviceCounts::default(),
            err: None,
        }
    }

    fn moe(&self, il: usize) -> &'e Moe {
        &self.engine.weights.layers[il].moe
    }

    fn failed(&self) -> bool {
        self.err.is_some() || self.run.failed()
    }

    /// Guesses layer `il`. `false` when it should not be: enough are
    /// already, or some expert it is expected to choose has no slot.
    fn guess(&mut self, il: usize, store: &'e Store) -> Result<bool, String> {
        let known = matches!(self.moe(il).selection, super::moe::Selection::ByToken(_));
        let open = self.guesses.iter().filter(|g| !g.known).count();
        if self.n > GUESSED_ROWS || (!known && open >= *self.depth) {
            return Ok(false);
        }
        if let Some(expected) = self.expected[il].take() {
            let keys: Vec<ExpertKey> = expected.eids.iter().map(|&e| key(il, e)).collect();
            if !store.all_resident(keys.iter().copied()) {
                // The device has the layers before to go on with.
                self.run.submit();
            }
            let leases = self
                .moe(il)
                .routed
                .stored_leases(&expected.eids, Admission::Ranked);
            let leases = leases.map_err(|e| unread(il, &e))?;
            let all = leases.iter().all(|l| l.slot().is_some());
            for (e, lease) in expected.eids.into_iter().zip(leases) {
                match lease.slot() {
                    Some(_) => self.pins.push(lease),
                    None => self.spare.push(((il, e), lease)),
                }
            }
            if !all {
                return Ok(false);
            }
        }
        let experts = self.moe(il).routed.n_experts();
        let held = store.held((0..experts).map(|e| key(il, e)));
        let slot_of = self.pin(held);
        if slot_of.iter().all(|&s| s == NO_SLOT) {
            return Ok(false);
        }
        self.run.guess(il, &slot_of);
        self.guesses.push(Guess {
            il,
            held: slot_of.iter().map(|&s| s != NO_SLOT).collect(),
            known,
        });
        Ok(true)
    }

    /// The slots of `leases`, [`NO_SLOT`] for one without, which are the
    /// batch's to let go from here on: after a wait, whatever returns early
    /// in between. A launch gets the slots it names from here, so it names
    /// none that is not pinned.
    fn pin(&mut self, leases: impl IntoIterator<Item = Option<ExpertLease>>) -> Vec<u32> {
        let pin = |lease: Option<ExpertLease>| {
            let slot = lease.as_ref().and_then(ExpertLease::slot);
            self.pins.extend(lease.filter(|_| slot.is_some()));
            slot.unwrap_or(NO_SLOT)
        };
        leases.into_iter().map(pin).collect()
    }

    /// What layer `il` chose, `[n][top_k]`.
    fn chosen(&self, il: usize) -> Result<Vec<usize>, String> {
        let experts = self.moe(il).routed.n_experts();
        let ids = self.run.routes(il).into_iter().map(|e| match e {
            e if (0..experts as i32).contains(&e) => Ok(e as usize),
            e => Err(format!("layer {il}'s router chose expert {e} of {experts}")),
        });
        ids.collect()
    }

    /// Waits for what is encoded, checks the guesses, and gives the first
    /// layer that lacks its experts what it lacks. The layer to go on with
    /// after `il`, the last one encoded.
    fn settle(&mut self, il: usize) -> Result<usize, String> {
        self.run.settle();
        if self.run.failed() {
            return Ok(il + 1);
        }
        let guesses = std::mem::take(&mut self.guesses);
        self.counts.guessed += guesses.len() as u64;
        let mut right = 0;
        for (i, g) in guesses.iter().enumerate() {
            let ids = self.chosen(g.il)?;
            if ids.iter().all(|&e| g.held[e]) {
                self.used(g.il, &ids)?;
                self.counts.gpu_products += ids.len() as u64;
                right += usize::from(!g.known);
                continue;
            }
            self.counts.missed += 1;
            self.counts.in_vain += (guesses.len() - i - 1) as u64;
            let after = guesses[i + 1..].iter().map(|g| g.il).chain(self.open);
            for later in after.take(EXPECTED_LAYERS).collect::<Vec<_>>() {
                self.expect(later)?;
            }
            self.open = None;
            self.pins.clear();
            *self.depth = next_depth(*self.depth, right, true, self.engine.hp.n_layer);
            self.few(g.il, ids, true)?;
            return Ok(g.il + 1);
        }
        self.pins.clear();
        *self.depth = next_depth(*self.depth, right, false, self.engine.hp.n_layer);
        if let Some(open) = self.open.take() {
            let ids = self.chosen(open)?;
            match self.n > GUESSED_ROWS {
                true => self.wide(open, ids)?,
                false => self.few(open, ids, false)?,
            }
        }
        Ok(il + 1)
    }

    /// Reads ahead what layer `il` chose behind a layer that lacked an
    /// expert.
    fn expect(&mut self, il: usize) -> Result<(), String> {
        let Some(store) = store_of(self.moe(il)) else {
            return Ok(());
        };
        let mut eids = self.chosen(il)?;
        eids.sort_unstable();
        eids.dedup();
        let keys: Vec<ExpertKey> = eids.iter().map(|&e| key(il, e)).collect();
        let _reads = store.prefetch_predicted(&keys);
        self.expected[il] = Some(Expected { eids, _reads });
        Ok(())
    }

    /// Counts what a layer chose, for the placement and the store's policy,
    /// and tells the store that the experts in it were used.
    fn used(&mut self, il: usize, ids: &[usize]) -> Result<(), String> {
        let moe = &self.moe(il).routed;
        moe.activation_counts.record(ids);
        let mut eids = ids.to_vec();
        eids.sort_unstable();
        eids.dedup();
        let leases = moe.stored_leases(&eids, Admission::Ranked);
        leases.map(drop).map_err(|e| unread(il, &e))
    }

    /// The entries of `eids`, whose bytes `leases` hold, on the CPU.
    fn on_host(
        &mut self,
        il: usize,
        eids: &[usize],
        leases: &[ExpertLease],
        entries: &BTreeMap<usize, Vec<usize>>,
        x: &[f32],
    ) -> Vec<(usize, Vec<f32>)> {
        let moe = self.moe(il);
        let d = self.engine.hp.n_embd;
        let mut rows = Vec::new();
        let experts = moe.routed.materialize_leases(eids, leases);
        for (e, weights) in eids.iter().zip(&experts) {
            for &entry in &entries[e] {
                let x = &x[entry / moe.routing.n_expert_used * d..][..d];
                rows.push((entry, run_expert_f32(weights, moe.expert_act, x)));
            }
        }
        self.counts.cpu_products += rows.len() as u64;
        rows
    }

    /// The experts of a narrow batch's layer: the device takes those in the
    /// slab, the CPU the others as they are read.
    fn few(&mut self, il: usize, ids: Vec<usize>, guessed: bool) -> Result<(), String> {
        let moe = self.moe(il);
        let store = store_of(moe).expect("a streamed layer");
        moe.routed.activation_counts.record(&ids);
        let entries = entries_by_expert(&ids);
        let eids: Vec<usize> = entries.keys().copied().collect();
        let held = store.held(eids.iter().map(|&e| key(il, e)));
        let mut slots: BTreeMap<usize, u32> = BTreeMap::new();
        let (mut here, mut missing) = (Vec::new(), Vec::new());
        for (&e, slot) in eids.iter().zip(self.pin(held)) {
            if slot == NO_SLOT {
                missing.push(e);
            } else {
                slots.insert(e, slot);
                here.push(e);
            }
        }
        let spare: Vec<_> = std::mem::take(&mut self.spare);
        let reads: Vec<usize> = missing
            .iter()
            .copied()
            .filter(|&e| !spare.iter().any(|(k, _)| *k == (il, e)))
            .collect();
        let _reads = moe.routed.prefetch_experts(&reads);
        let x = self.run.experts_input(il, guessed);
        if guessed {
            self.run.rewind(il);
        }
        if !here.is_empty() {
            let of: Vec<Option<u32>> = ids.iter().map(|e| slots.get(e).copied()).collect();
            self.counts.gpu_products += of.iter().flatten().count() as u64;
            self.run.products(il, &of);
            if !missing.is_empty() {
                self.run.submit();
            }
            let hits = moe.routed.stored_leases(&here, Admission::Ranked);
            hits.map_err(|e| unread(il, &e))?;
        }
        let mut rows = Vec::new();
        for ((_, e), lease) in spare
            .into_iter()
            .filter(|((l, e), _)| *l == il && missing.contains(e))
        {
            rows.extend(self.on_host(il, &[e], &[lease], &entries, &x));
        }
        // One token's worth at a time, which is what a small store can hold
        // beside the slab.
        for lot in reads.chunks(moe.routing.n_expert_used.max(1)) {
            let leases = moe.routed.stored_leases(lot, Admission::Ranked);
            let leases = leases.map_err(|e| unread(il, &e))?;
            rows.extend(self.on_host(il, lot, &leases, &entries, &x));
        }
        self.expected[il] = None;
        self.run.rows(il, &rows);
        self.run.sum(il);
        Ok(())
    }

    /// The entries of `at`'s experts, `(expert, its matrix in plane)`, on the
    /// device in a launch of their own.
    fn launch(
        &mut self,
        il: usize,
        x: &[f32],
        entries: &BTreeMap<usize, Vec<usize>>,
        plane: &MoePackedQ4<'_>,
        at: &[(usize, u32)],
    ) -> Result<Vec<(usize, Vec<f32>)>, String> {
        let (d, k) = (self.engine.hp.n_embd, self.moe(il).routing.n_expert_used);
        let of = at
            .iter()
            .flat_map(|(e, slot)| entries[e].iter().map(|&entry| (entry, *slot as i32)));
        let (of, slots): (Vec<usize>, Vec<i32>) = of.unzip();
        let input = of.iter().flat_map(|entry| &x[entry / k * d..][..d]);
        let input: Vec<f32> = input.copied().collect();
        let out = self.run.launch_rows(il, &input, plane, &slots);
        let out = out.map_err(|e| e.to_string())?;
        self.counts.gpu_products += of.len() as u64;
        let rows = out.chunks_exact(d).map(<[f32]>::to_vec);
        Ok(of.into_iter().zip(rows).collect())
    }

    /// The experts of a wide batch's layer, a lot at a time. Where the slab
    /// can hold them all they are pinned and run at once; where not, each lot
    /// runs over its own rows and makes room for the next.
    fn wide(&mut self, il: usize, ids: Vec<usize>) -> Result<(), String> {
        let moe = self.moe(il);
        let store = store_of(moe).expect("a streamed layer");
        moe.routed.activation_counts.record(&ids);
        let entries = entries_by_expert(&ids);
        let eids: Vec<usize> = entries.keys().copied().collect();
        let x = self.run.experts_input(il, false);
        let capacity = store.slot_count().unwrap_or(0).max(1);
        let at_once = eids.len() <= capacity;
        let lots: Vec<&[usize]> = eids.chunks(LOT.min(capacity)).collect();
        let mut slots: BTreeMap<usize, u32> = BTreeMap::new();
        let mut rows = Vec::new();
        let mut spare = None;
        let mut reads = lots.first().map(|lot| moe.routed.prefetch_experts(lot));
        for (i, lot) in lots.iter().enumerate() {
            let next = lots.get(i + 1).map(|lot| moe.routed.prefetch_experts(lot));
            let leases = moe.routed.stored_leases(lot, Admission::Required);
            let leases = leases.map_err(|e| unread(il, &e))?;
            reads = next;
            let mut on_gpu = Vec::new();
            for (&e, lease) in lot.iter().zip(leases) {
                match lease.slot() {
                    Some(_) => on_gpu.push((e, self.pin([Some(lease)])[0])),
                    // Other sequences hold every slot. The CPU's product is
                    // not the GEMM's, which rounds to half, and an answer
                    // must not depend on who else runs.
                    None => {
                        let spare = spare.get_or_insert_with(|| Spare::new(store));
                        let spare = spare.as_mut().map_err(|e| e.clone())?;
                        let plane = spare.holding(&moe.routed, &lease)?;
                        rows.extend(self.launch(il, &x, &entries, &plane, &[(e, 0)])?);
                    }
                }
            }
            if at_once {
                slots.extend(on_gpu);
            } else if !on_gpu.is_empty() {
                let plane = moe.routed.slab_plane().ok_or("no slab")?;
                rows.extend(self.launch(il, &x, &entries, &plane, &on_gpu)?);
            }
            if !at_once {
                // The launch was waited for.
                self.pins.clear();
            }
        }
        drop(reads);
        self.expected[il] = None;
        if !slots.is_empty() {
            let of: Vec<Option<u32>> = ids.iter().map(|e| slots.get(e).copied()).collect();
            self.counts.gpu_products += of.iter().flatten().count() as u64;
            self.run.products(il, &of);
        }
        rows.sort_unstable_by_key(|(entry, _)| *entry);
        self.run.rows(il, &rows);
        self.run.sum(il);
        Ok(())
    }
}

/// One slot of the device's memory outside the store's, for an expert that
/// found none there. What reads it is waited for before it is written again.
struct Spare(MetalSlotSlab);

impl Spare {
    fn new(store: &Store) -> Result<Self, String> {
        let slot_bytes = store.slab().map_or(0, |s| s.slot_bytes);
        MetalSlotSlab::metal(1, 1, slot_bytes).map(Self)
    }

    /// The slot as a plane of one matrix, with the expert `lease` holds.
    fn holding(
        &mut self,
        moe: &MoeWeights,
        lease: &ExpertLease,
    ) -> Result<MoePackedQ4<'_>, String> {
        let mut bytes = lease.bytes().to_vec();
        bytes.resize(self.0.geometry().row_bytes[0], 0);
        self.0.write_slot(0, 0, &bytes)?;
        let plane = SlabView::of(&self.0).and_then(|view| moe.plane_over(&view));
        plane.ok_or_else(|| "a slot no kernel can index".to_string())
    }
}

fn unread(il: usize, e: &std::io::Error) -> String {
    format!("an expert of layer {il} could not be read: {e}")
}

impl BatchExec for Batch<'_, '_, '_> {
    type Out = Result<(Vec<f32>, DeviceCounts), String>;

    fn mixer(&mut self, il: usize) {
        if !self.failed() {
            self.run.mixer(il);
        }
    }

    fn ffn(&mut self, il: usize) {
        if self.failed() {
            return;
        }
        self.run.route(il);
        let Some(store) = store_of(self.moe(il)) else {
            return self.run.resident(il);
        };
        match self.guess(il, store) {
            Ok(true) => (),
            Ok(false) => self.open = Some(il),
            Err(why) => self.err = Some(why),
        }
    }

    fn next(&mut self, il: usize) -> usize {
        let last = il + 1 == self.engine.hp.n_layer;
        if self.failed() || (self.open.is_none() && (!last || self.guesses.is_empty())) {
            return il + 1;
        }
        if self.open.is_none() {
            // The logits too are encoded before the guesses are checked.
            self.run.output();
        }
        self.settle(il).unwrap_or_else(|why| {
            self.err = Some(why);
            il + 1
        })
    }

    fn finish(mut self) -> Self::Out {
        if let Some(why) = self.err {
            return Err(why);
        }
        self.run.output();
        self.run.settle();
        if !self.run.failed() {
            for (il, l) in self.engine.weights.layers.iter().enumerate() {
                if store_of(&l.moe).is_none() {
                    let ids = self.chosen(il)?;
                    l.moe.routed.activation_counts.record(&ids);
                }
            }
        }
        let (logits, cost) = self.run.finish().map_err(|e| e.to_string())?;
        let counts = DeviceCounts {
            batches: 1,
            submitted: cost.submitted,
            waits: cost.waits,
            ..self.counts
        };
        Ok((logits, counts))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Twice the right ones in a row; a miss starts over from there, and one
    /// layer is always tried.
    #[test]
    fn the_run_goes_as_far_ahead_as_it_was_right() {
        assert_eq!(next_depth(1, 1, false, 43), 2);
        assert_eq!(
            next_depth(8, 3, false, 43),
            8,
            "stopped by a wait, not a miss"
        );
        assert_eq!(next_depth(40, 40, false, 43), 43);
        assert_eq!(next_depth(43, 3, true, 43), 6);
        assert_eq!(next_depth(43, 0, true, 43), 1);
    }
}
