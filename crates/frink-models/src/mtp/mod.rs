//! The multi-token-prediction head some files carry after their trunk
//! (`crate::mtp_blocks`), run as a drafter: llama.cpp's `--spec-type
//! draft-mtp`.
//!
//! # The graph
//!
//! Every `graph_mtp` in [`MTP_GRAPHS`] is the family's own layer between a
//! new input and the final norm (`qwen35.cpp:520-720`):
//!
//! ```text
//! x      = eh_proj([enorm(embedding of token p) | hnorm(h of p - 1)])
//! h_p    = norm(layer(x))
//! logits = head(h_p)
//! ```
//!
//! `h` is the target's stream after its final norm (`t_h_nextn`,
//! [`FINAL_NORM_TAP`]) for a token the target has seen, and the head's own
//! `h_p` for one it drafted itself.
//!
//! So the head loads as a model of one layer ([`view`]) through the loader
//! and the kernels every other model takes, and nothing here restates a
//! layer. What a file leaves out it shares with the target: the final norm
//! (`nextn.shared_head_norm`), the output head (`nextn.shared_head_head`)
//! and the token table (`nextn.embed_tokens`).
//!
//! `qwen4exp`'s head reads the target's residual streams and runs on that
//! model's engine (`crate::models::qwen4exp`).
//!
//! Refused by name: a family whose graph llama.cpp does not have or frink
//! does not run yet, more than one block (`step35`, `mimo2` and `hy-v3`
//! chain theirs), and a trimmed draft vocabulary (`d2t`).
//!
//! Evidence: `tests/mtp_graphs.rs`, against libllama.

mod view;

use std::borrow::Cow;
use std::sync::Arc;

use frink_core::cache::KvCache;
use frink_gguf::ShardedGguf;

use crate::config::ModelConfig;
use crate::decoder::{Decoder, FINAL_NORM_TAP};
use crate::loader::{LoadError, MtpInput};
use crate::stream_head::{ForkHead, HeadDrafter, StreamHead};

/// The families whose MTP graph is held to libllama, and the graph.
pub const MTP_GRAPHS: &[(&str, &str)] = &[
    ("cohere2moe", "src/models/cohere2moe.cpp:278"),
    ("glm4moe", "src/models/glm4-moe.cpp:131"),
    ("mellum", "src/models/mellum.cpp:240"),
    ("qwen35", "src/models/qwen35.cpp:531"),
    ("qwen35moe", "src/models/qwen35moe.cpp:576"),
    ("qwen3next", "src/models/qwen3next.cpp:609"),
];

/// Why a file's own head cannot draft for it.
#[derive(Debug, thiserror::Error)]
pub enum MtpError {
    #[error("this file has no MTP block (`{0}.nextn_predict_layers` is 0 or absent)")]
    NoBlock(String),
    #[error("the MTP head of `{0}` is not implemented; frink runs those of {1}")]
    Family(String, String),
    #[error("this file has {0} MTP blocks, and frink drafts with a single one")]
    Chained(usize),
    #[error(
        "this file's MTP head drafts from a trimmed vocabulary (`d2t`), which frink does not read"
    )]
    TrimmedVocabulary,
    #[error("the MTP block is {head} wide with {head_vocab} tokens, and the target {target} with {target_vocab}")]
    Mismatch {
        head: usize,
        head_vocab: usize,
        target: usize,
        target_vocab: usize,
    },
    #[error("the MTP block: {0}")]
    Rows(String),
    #[error(transparent)]
    Load(#[from] LoadError),
}

/// One sequence's drafts from an [`MtpHead`].
pub type MtpDrafter = HeadDrafter<Arc<MtpHead>>;

/// A file's MTP block, loaded once and shared by every [`MtpDrafter`].
pub struct MtpHead {
    layer: Decoder,
    input: MtpInput,
}

impl MtpHead {
    /// Loads the block of the checkpoint at `path`: the file `target` was
    /// read from, whose mapping it then shares, or one that holds the head
    /// alone. Its KV takes the target's types.
    pub fn load(
        path: impl AsRef<std::path::Path>,
        target: &ModelConfig,
        rope: &crate::rope_overrides::RopeOverrides,
    ) -> Result<Self, MtpError> {
        let file = ShardedGguf::open(path).map_err(LoadError::from)?;
        let arch = file
            .metadata_str("general.architecture")
            .unwrap_or_default()
            .to_string();
        if !MTP_GRAPHS.iter().any(|(name, _)| *name == arch) {
            let known: Vec<&str> = MTP_GRAPHS.iter().map(|(name, _)| *name).collect();
            return Err(MtpError::Family(arch, known.join(", ")));
        }
        let whole = ModelConfig::from_gguf_with_rope(&file, rope)?;
        match whole.n_mtp_blocks {
            0 => return Err(MtpError::NoBlock(arch)),
            1 => {}
            chained => return Err(MtpError::Chained(chained)),
        }
        if file.find_tensor("d2t").is_some() || file.find_tensor("d2t.weight").is_some() {
            return Err(MtpError::TrimmedVocabulary);
        }

        let view = view::one_layer(&file, &arch, &whole)?;
        let mut config = ModelConfig::from_gguf_with_rope(&view, rope)?;
        config.kv_types = target.kv_types;
        config.flash_attn = target.flash_attn;
        // `cohere2moe.cpp:36-39` ropes its MTP block though it does not
        // slide, and no other family leaves a layer unrotated.
        config.rope_layers = crate::rope_layers::RopeLayers::All;
        let input = MtpInput::load(&file, whole.n_layers, &config)?;
        let mut layer = Decoder::from_open_gguf(&view, config, None)?;
        // A drafted token is always taken back, so nothing may be evicted.
        layer.kv_window = crate::decoder::KvWindowPolicy::off();

        // The rows are refused here or never.
        layer
            .token_rows(&[], 0, crate::decoder::RowAttention::Causal)
            .map_err(MtpError::Rows)?;
        let head = MtpHead { layer, input };
        head.check_target(target)?;
        Ok(head)
    }

    /// Whether this head can read `target`'s rows and draft its tokens.
    pub fn check_target(&self, target: &ModelConfig) -> Result<(), MtpError> {
        let head = &self.layer.config;
        if (head.hidden_dim, head.vocab_size) == (target.hidden_dim, target.vocab_size) {
            return Ok(());
        }
        Err(MtpError::Mismatch {
            head: head.hidden_dim,
            head_vocab: head.vocab_size,
            target: target.hidden_dim,
            target_vocab: target.vocab_size,
        })
    }
}

/// The target layers an MTP head reads: none, but the final norm.
const MTP_TAPS: &[usize] = &[FINAL_NORM_TAP];

impl ForkHead for Arc<MtpHead> {
    fn fork_kv(&self, kv: &mut Vec<KvCache>) -> Vec<KvCache> {
        self.layer.fork_kv(kv, 1).remove(0)
    }
}

impl StreamHead for Arc<MtpHead> {
    type Kv = Vec<KvCache>;

    fn target_layers(&self) -> &[usize] {
        MTP_TAPS
    }

    fn width(&self) -> usize {
        self.layer.config.hidden_dim
    }

    fn new_kv(&self) -> Vec<KvCache> {
        self.layer.config.new_kv_caches()
    }

    fn truncate(&self, kv: &mut Vec<KvCache>, len: usize) {
        self.layer.truncate_kv(kv, len);
    }

    fn target_rows<'a>(&self, features: &'a [Vec<f32>]) -> Cow<'a, [Vec<f32>]> {
        Cow::Borrowed(features)
    }

    /// `h_p` of the tokens from `start_pos` on, each beside the row of the
    /// token before it.
    fn forward<'a>(
        &self,
        tokens: &[usize],
        before: impl Iterator<Item = &'a [f32]>,
        start_pos: usize,
        kv: &mut Vec<KvCache>,
    ) -> Option<Vec<Vec<f32>>> {
        let eps = self.layer.config.rms_norm_eps;
        let mut pairs = Vec::with_capacity(tokens.len() * self.input.proj.cols());
        for (&token, h) in tokens.iter().zip(before) {
            let embedding = self.layer.embedding.dequant_row(token);
            pairs.extend(self.input.embd_norm.apply(&embedding, eps));
            pairs.extend(self.input.hidden_norm.apply(h, eps));
        }
        let rows = self.input.proj.apply_batch(&pairs, tokens.len());
        let rows = self.layer.forward_token_rows(&rows, start_pos, kv);
        Some(rows.expect("the rows were admitted when the head was loaded"))
    }

    fn logits(&self, h: &[f32]) -> Option<Vec<f32>> {
        Some(self.layer.project(h))
    }
}
