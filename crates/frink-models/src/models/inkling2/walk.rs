//! A batch's walk over the cache slots, ONE body for wherever its
//! layers run (ADR 0004): the host body ([`HostExec`], `graph`) or the
//! device run (`super::metal`, #746).
//!
//! The walk decides which slot runs which physical layer, which earlier
//! activations are the residual blocks, and, for `inkling2_loop`, the
//! passes and the bank each looped pass reads its messages from
//! (`inkling2.cpp:470-481`, `inkling2-loop.cpp:76-123`). An executor
//! decides only how one layer, one mix of messages, the embedding and
//! the output are computed. An activation is whatever the executor
//! names it by: a host vector, or a row of the device pool.

use super::graph::{embed, layer, mix, output, Step};
use super::{Inkling2Engine, SlotState};

/// Where a batch's layers run: one token on the host, as many as the
/// caller has on the device.
pub(crate) trait BatchExec {
    /// One activation, `[n_embd]` of every token of the batch.
    type Act: Clone;
    /// What the walk hands back: the last token's logits, or the device's error.
    type Out;
    fn embed(&mut self, tokens: &[usize]) -> Self::Act;
    /// Cache slot `slot` runs physical layer `ip` on `cur`. `looped` is
    /// the core layer's index (`ip - loop.start`) on a pass after the
    /// first, whose messages the last [`Self::messages`] computed.
    fn layer(
        &mut self,
        slot: usize,
        ip: usize,
        cur: Self::Act,
        blocks: &mut Vec<Self::Act>,
        looped: Option<usize>,
    ) -> Self::Act;
    /// The messages of core layer `core_layer` for the pass about to
    /// run: the mix of the previous pass's bank and output.
    fn messages(&mut self, bank: &[Self::Act], bank_out: &Self::Act, core_layer: usize);
    fn output(self, cur: Self::Act, blocks: &[Self::Act]) -> Self::Out;
}

/// `tokens` through `exec`: the embedding, every slot in the walk's
/// order, the output.
pub(crate) fn run_batch<E: BatchExec>(
    engine: &Inkling2Engine,
    mut exec: E,
    tokens: &[usize],
) -> E::Out {
    let cur = exec.embed(tokens);
    let mut blocks = Vec::new();
    let cur = match &engine.core {
        None => {
            (0..engine.n_slots()).fold(cur, |cur, il| exec.layer(il, il, cur, &mut blocks, None))
        }
        Some(core) => {
            let n_phys = engine.hp.n_layer;
            let mut cur = cur;
            for il in 0..core.start {
                cur = exec.layer(il, il, cur, &mut blocks, None);
            }
            let prelude = cur.clone();
            let prelude_blocks = blocks.clone();
            for pass in 0..core.passes {
                // The previous pass's bank: its blocks after the first
                // core block, and its output; the pass itself restarts
                // from the prelude.
                let bank = (pass > 0).then(|| {
                    let prev = std::mem::replace(&mut blocks, prelude_blocks.clone());
                    let out = std::mem::replace(&mut cur, prelude.clone());
                    (prev[prelude_blocks.len() + 1..].to_vec(), out)
                });
                for ip in core.start..core.end {
                    let ci = ip - core.start;
                    match &bank {
                        None => cur = exec.layer(ip, ip, cur, &mut blocks, None),
                        Some((bank, bank_out)) => {
                            let il = n_phys + (pass - 1) * core.len() + ci;
                            exec.messages(bank, bank_out, ci);
                            cur = exec.layer(il, ip, cur, &mut blocks, Some(ci));
                        }
                    }
                }
            }
            for il in core.end..n_phys {
                cur = exec.layer(il, il, cur, &mut blocks, None);
            }
            cur
        }
    };
    exec.output(cur, &blocks)
}

/// The host body: every op in `graph`, rounded as ggml's CPU rounds it.
pub(crate) struct HostExec<'a> {
    pub(crate) engine: &'a Inkling2Engine,
    pub(crate) slots: &'a mut [SlotState],
    pub(crate) step: Step,
    /// The last [`BatchExec::messages`], `[4, n_embd]`.
    pub(crate) msgs: Vec<f32>,
}

impl BatchExec for HostExec<'_> {
    type Act = Vec<f32>;
    type Out = Vec<f32>;

    fn embed(&mut self, tokens: &[usize]) -> Vec<f32> {
        let [token] = *tokens else {
            unreachable!("the host body walks one token at a time");
        };
        embed(self.engine, token)
    }

    fn layer(
        &mut self,
        slot: usize,
        ip: usize,
        cur: Vec<f32>,
        blocks: &mut Vec<Vec<f32>>,
        looped: Option<usize>,
    ) -> Vec<f32> {
        let engine = self.engine;
        let looped = looped.map(|ci| {
            let core = engine.core.as_ref().expect("a looped layer has a core");
            (&self.msgs[..], &core.layers[ci])
        });
        layer(
            engine,
            &mut self.slots[slot],
            ip,
            cur,
            blocks,
            self.step,
            looped,
        )
    }

    fn messages(&mut self, bank: &[Vec<f32>], bank_out: &Vec<f32>, core_layer: usize) {
        let core = self.engine.core.as_ref().expect("messages have a core");
        let query = &core.layers[core_layer].msg_query;
        self.msgs = mix(bank, bank_out, query, self.engine.hp.n_embd);
    }

    fn output(self, cur: Vec<f32>, blocks: &[Vec<f32>]) -> Vec<f32> {
        output(self.engine, &cur, blocks)
    }
}
