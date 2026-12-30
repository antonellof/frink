//! `t5`: `src/models/t5.cpp` at the pin. An encoder reads the whole
//! prompt, and a decoder writes the answer from a start token of its own,
//! looking at the encoder's rows in every layer.
//!
//! Neither rotates: a position is a bias on the self-attention's scores
//! ([`position`]). The scores are not divided by the head width either,
//! and a head may be wider than `n_embd / n_head`. The encoder is shared
//! with [`super::t5encoder`], the attention over its rows is
//! [`crate::cross_attention`].
//!
//! It is driven as `llama-completion` drives it
//! (`tools/completion/completion.cpp:527-541`): `llama_encode` over the
//! prompt, then `llama_decode` from the start token. llama-server has no
//! such step for a text prompt, so frink's server refuses the
//! architecture.
//!
//! The matrix products run on the selected device, one at a time; the
//! attentions, the norms and the activations stay on the CPU.
//!
//! Evidence: `tests/t5_graphs.rs`, against libllama.

mod decoder;
mod encoder;
mod layers;
pub(crate) mod load;
mod position;

pub use encoder::{EncoderContext, T5Encoder};
pub use load::load_t5_engine;

use frink_core::attention::FlashAttn;
use frink_core::kernel_registry as reg;
use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::WeightMatrix;

use crate::cross_attention::Heads;
use crate::engine::{Engine, ExpertMap, Placement};
use decoder::{LayerState, T5Decoder};

/// `general.architecture`.
pub const ARCH: &str = "t5";

#[derive(Debug, Clone)]
pub struct T5Hparams {
    /// The encoder's layers.
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub n_buckets: usize,
    pub rms_eps: f32,
    pub n_ctx_train: usize,
}

impl T5Hparams {
    /// `kq_scale` is 1 in all three attentions.
    fn heads(&self) -> Heads {
        Heads {
            n_head: self.n_head,
            n_head_kv: self.n_head,
            head_dim: self.head_dim,
            kq_scale: 1.0,
        }
    }
}

/// The T5 engine.
pub struct T5Engine {
    pub hp: T5Hparams,
    tok_embd: WeightMatrix,
    encoder: T5Encoder,
    decoder: T5Decoder,
    /// What the decoder's text starts with.
    start: usize,
    /// The decoder's own K and V (`--ctk`).
    pub kv_dtype: KvDtype,
    /// `-fa`: the attention over the encoder's rows, and the rounding of
    /// the position biases. The self-attentions never run flash attention.
    pub flash_attn: FlashAttn,
}

/// One sequence's history: nothing before the encoder has read a prompt.
#[derive(Default)]
pub struct T5State {
    n_past: usize,
    layers: Option<Vec<LayerState>>,
}

pub(crate) fn embed(tok_embd: &WeightMatrix, tokens: impl Iterator<Item = usize>) -> Vec<f32> {
    tokens.flat_map(|t| tok_embd.dequant_row(t)).collect()
}

impl T5Engine {
    /// The encoder's rows for `tokens`: `llama_encode`.
    pub fn encoder_rows(&self, tokens: &[usize]) -> Vec<f32> {
        let x = embed(&self.tok_embd, tokens.iter().copied());
        let ctx = EncoderContext {
            causal: false,
            flash: self.flash_attn != FlashAttn::Off,
        };
        self.encoder.forward(&self.hp, x, tokens.len(), ctx)
    }

    fn matrices(&self) -> impl Iterator<Item = &WeightMatrix> {
        let own = self.encoder.matrices().chain(self.decoder.matrices());
        own.chain([&self.tok_embd])
    }

    /// Resolves every kernel the engine will take, before the registry is
    /// sealed.
    fn probe_kernels(&self) {
        if reg::enabled() {
            self.matrices().for_each(|m| m.probe_kernels("t5"));
        }
    }
}

impl Engine for T5Engine {
    type State = T5State;

    fn new_state(&self) -> T5State {
        T5State::default()
    }

    fn vocab_size(&self) -> usize {
        self.hp.n_vocab
    }

    fn expert_map(&self) -> ExpertMap {
        ExpertMap::none(Placement::products())
    }

    fn encode_prompt(&self, tokens: &[usize], state: &mut T5State) -> Option<usize> {
        frink_core::par::on_workers(|| {
            let rows = self.encoder_rows(tokens);
            *state = T5State {
                n_past: 0,
                layers: Some(self.decoder.begin(&rows, tokens.len(), self.kv_dtype)),
            };
        });
        Some(self.start)
    }

    fn forward_token_on_worker(&self, token: usize, pos: usize, state: &mut T5State) -> Vec<f32> {
        assert_eq!(pos, state.n_past, "T5's decoder is fed in order");
        let layers = state.layers.as_mut();
        let layers = layers.expect("T5's decoder reads what `encode_prompt` wrote");
        let x = self.tok_embd.dequant_row(token);
        let last = self
            .decoder
            .forward(&self.hp, layers, x, pos, self.flash_attn);
        state.n_past += 1;
        self.decoder
            .output
            .as_ref()
            .unwrap_or(&self.tok_embd)
            .apply(&last)
    }
}
