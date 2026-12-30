//! One sequence of a Gemma 4 that is drafted for: the host body, a token
//! at a time, with the positions a rejected draft leaves cut again.
//!
//! It hands out one tap, [`ASSISTANT_TAP`]: all that the target's drafter
//! ([`crate::models::gemma4_assistant`]) reads of it. llama.cpp gives the
//! drafter the target's own cache; here it gets the rows and keeps them, so
//! that neither borrows the other between forwards.
//!
//! There is no batched forward behind [`VerifySequence::verify`], so
//! a verified block costs what its tokens cost one by one.

use frink_core::par;

use crate::decoder::StepFailed;
use crate::gemma4_engine::{Gemma4DecodeState, Gemma4Engine, Gemma4Hparams};
use crate::speculative::target::{Answered, Seen, TargetRows, VerifySequence};

/// The row after the final norm, then K and V of the last sliding layer and
/// K and V of the last full one, each as its cache stores it.
pub const ASSISTANT_TAP: usize = usize::MAX - 2;

/// Tokens of a prompt shown at once, so that a long one's rows are not all
/// held twice.
const SHOWN: usize = 256;

/// The caches the two layers a drafter reads are served from
/// (`get_memory_layers`, `gemma4-assistant.cpp`): the target's last but one
/// layer, which slides, and its last, which does not.
pub(crate) fn shared_slots(hp: &Gemma4Hparams) -> [usize; 2] {
    [hp.kv_slot(hp.n_layer - 2), hp.kv_slot(hp.n_layer - 1)]
}

pub struct Gemma4Sequence<'e> {
    engine: &'e Gemma4Engine,
    state: Gemma4DecodeState,
}

impl<'e> Gemma4Sequence<'e> {
    pub fn new(engine: &'e Gemma4Engine) -> Self {
        Self {
            engine,
            state: engine.new_state(),
        }
    }

    /// Runs `token`; its row after the final norm.
    fn step(&mut self, token: usize) -> Vec<f32> {
        let pos = self.positions();
        let (engine, state) = (self.engine, &mut self.state);
        par::on_workers(|| engine.final_row_host(token, pos, state))
    }

    fn logits(&self, row: &[f32]) -> Vec<f32> {
        par::on_workers(|| self.engine.logits_host(row))
    }

    /// Whether `taps` asks for [`ASSISTANT_TAP`].
    fn tapped(taps: &[usize]) -> bool {
        assert!(
            matches!(taps, [] | [ASSISTANT_TAP]),
            "Gemma 4 hands out what its assistant reads, not {taps:?}"
        );
        !taps.is_empty()
    }

    /// `row` with the K/V of the newest position behind it.
    fn features(&self, mut row: Vec<f32>) -> Vec<f32> {
        for slot in shared_slots(&self.engine.hp) {
            let cache = self.state.kv[slot].as_ref().expect("an owned cache");
            for rows in [cache.k_rows(), cache.v_rows()] {
                let width = rows.len() / cache.rows();
                let newest = rows.slice(rows.len() - width..rows.len());
                row.extend_from_slice(&newest.to_f32_cow());
            }
        }
        row
    }
}

impl VerifySequence for Gemma4Sequence<'_> {
    fn positions(&self) -> usize {
        let owned = self.state.kv.iter().flatten().next();
        owned.map_or(0, |cache| cache.positions())
    }

    fn rollback_limit(&self) -> usize {
        usize::MAX
    }

    fn prompt(
        &mut self,
        tokens: &[usize],
        taps: &[usize],
        seen: Seen<'_>,
    ) -> Result<Answered, StepFailed> {
        let tapped = Self::tapped(taps);
        let mut last = Vec::new();
        for shown in tokens.chunks(SHOWN) {
            let start = self.positions();
            let mut features = Vec::new();
            for &token in shown {
                last = self.step(token);
                if tapped {
                    features.push(self.features(last.clone()));
                }
            }
            if tapped {
                seen(start, shown, &features);
            }
        }
        Ok(Answered {
            logits: self.logits(&last),
            hidden: Vec::new(),
        })
    }

    fn verify(&mut self, tokens: &[usize], taps: &[usize]) -> Result<TargetRows, StepFailed> {
        let tapped = Self::tapped(taps);
        let mut rows = TargetRows {
            logits: Vec::with_capacity(tokens.len()),
            hidden: Vec::new(),
            features: Vec::new(),
        };
        for &token in tokens {
            let row = self.step(token);
            rows.logits.push(self.logits(&row));
            if tapped {
                rows.features.push(self.features(row));
            }
        }
        Ok(rows)
    }

    /// Nothing to keep: every cache is cut at any position.
    fn mark(&mut self) {}

    fn undo(&mut self, len: usize) -> Result<bool, StepFailed> {
        for cache in self.state.kv.iter_mut().flatten() {
            cache.truncate(len);
        }
        Ok(false)
    }
}
