//! A sequence that can be taken back past a rejected draft.
//!
//! K, V and the index keys are cut at any position. A delta net's state
//! and the n-gram convolution's history hold every token at once and
//! cannot be: they are copied before a batch that may be rejected, put
//! back, and the tokens that stay are run again, as for the other
//! recurrent targets (`frink_core::cache::KvCheckpoint`). llama.cpp
//! replays them inside the op (`rs_replay`), from the inputs it kept of the
//! batch, and arrives at the same state.

use frink_core::recurrent_state::RecurrentState;

use super::graph::{Input, Rows, Want};
use super::{ple, LayerState, Mixer, Qwen4expEngine, Qwen4expState};
use crate::decoder::StepFailed;
use crate::engine::Engine;
use crate::speculative::target::{Answered, Seen, TargetRows, VerifySequence};

/// The one tap of this target (`t_h_nextn`): every residual stream after
/// the last layer, before the output reduces them.
pub const STREAMS_TAP: usize = usize::MAX - 1;

/// What of a sequence cannot be cut, as it was after `rows`.
struct Checkpoint {
    rows: usize,
    linear: Vec<RecurrentState>,
    ple: Option<ple::PleState>,
    #[cfg(feature = "metal")]
    device: Option<frink_metal::qwen4exp::DeviceCheckpoint>,
}

impl Qwen4expState {
    fn checkpoint(&self) -> Checkpoint {
        let linear = self.layers.iter().filter_map(|l| match l {
            LayerState::Linear(s) => Some(s.clone()),
            LayerState::Full(_) => None,
        });
        Checkpoint {
            rows: self.placed.len(),
            linear: linear.collect(),
            ple: self.ple.clone(),
            #[cfg(feature = "metal")]
            device: self.device.as_ref().map(|d| d.checkpoint()),
        }
    }

    fn restore(&mut self, engine: &Qwen4expEngine, at: &Checkpoint) {
        let mut linear = at.linear.iter();
        for layer in &mut self.layers {
            if let LayerState::Linear(s) = layer {
                s.clone_from(linear.next().expect("one state per delta net"));
            }
        }
        self.ple.clone_from(&at.ple);
        #[cfg(feature = "metal")]
        if let (Some(device), Some(at)) = (&mut self.device, &at.device) {
            device.restore(at);
        }
        self.cut(engine, at.rows);
    }

    /// Leaves the first `len` positions of every full-attention layer,
    /// which is all an MTP block has.
    pub(super) fn cut(&mut self, engine: &Qwen4expEngine, len: usize) {
        for (layer, state) in engine.weights.layers.iter().zip(&mut self.layers) {
            if let (Mixer::Full(a), LayerState::Full(cache)) = (&layer.mixer, state) {
                a.truncate(&engine.hp, cache, len);
            }
        }
        #[cfg(feature = "metal")]
        if let Some(device) = &mut self.device {
            device.cut(len);
        }
        self.placed.cut(len);
    }
}

/// One sequence of the engine, as a loop that verifies drafts drives it.
pub struct Qwen4expSequence<'e> {
    engine: &'e Qwen4expEngine,
    state: Qwen4expState,
    /// The last mark, and the tokens run since.
    mark: Option<(Checkpoint, Vec<usize>)>,
}

impl<'e> Qwen4expSequence<'e> {
    pub fn new(engine: &'e Qwen4expEngine) -> Self {
        Self {
            engine,
            state: engine.new_state(),
            mark: None,
        }
    }

    fn checked<T>(&self, answer: T) -> Result<T, StepFailed> {
        self.state.failed.clone().map_or(Ok(answer), Err)
    }

    /// Whether `taps` asks for the streams.
    fn streams(taps: &[usize]) -> bool {
        assert!(
            matches!(taps, [] | [STREAMS_TAP]),
            "Qwen4 hands out its streams after the last layer, not {taps:?}"
        );
        !taps.is_empty()
    }

    fn note(&mut self, tokens: &[usize]) {
        if let Some((_, since)) = &mut self.mark {
            since.extend_from_slice(tokens);
        }
    }
}

impl VerifySequence for Qwen4expSequence<'_> {
    fn positions(&self) -> usize {
        self.state.placed.len()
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
        let (engine, start) = (self.engine, self.state.placed.next());
        self.note(tokens);
        let seen = Self::streams(taps).then_some(seen);
        let logits = engine.prompt(tokens, start, &mut self.state, seen);
        self.checked(Answered {
            logits,
            hidden: Vec::new(),
        })
    }

    fn verify(&mut self, tokens: &[usize], taps: &[usize]) -> Result<TargetRows, StepFailed> {
        let (engine, start) = (self.engine, self.state.placed.next());
        self.note(tokens);
        let want = Want {
            logits: Rows::Every,
            streams: Self::streams(taps),
        };
        let answer = engine.batch(Input::Tokens(tokens), start, &mut self.state, want);
        let logits = answer.logits.chunks_exact(engine.hp.n_vocab);
        self.checked(TargetRows {
            logits: logits.map(<[f32]>::to_vec).collect(),
            hidden: Vec::new(),
            features: engine.stream_rows(&answer),
        })
    }

    fn mark(&mut self) {
        self.mark = Some((self.state.checkpoint(), Vec::new()));
    }

    fn undo(&mut self, len: usize) -> Result<bool, StepFailed> {
        let (at, since) = self.mark.as_mut().expect("a batch was marked before it");
        let kept = len.checked_sub(at.rows);
        since.truncate(kept.expect("a block is not undone past its mark"));
        self.state.restore(self.engine, at);
        if since.is_empty() {
            return self.checked(false);
        }
        let want = Want {
            logits: Rows::None,
            streams: false,
        };
        let (engine, start) = (self.engine, self.state.placed.next());
        engine.batch(Input::Tokens(since), start, &mut self.state, want);
        self.checked(true)
    }
}
