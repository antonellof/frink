//! The hyperparameters `llama_model_dflash::load_arch_hparams` reads
//! (`dflash.cpp:7-125`), and the refusals for the graphs this file does
//! not build.

use frink_gguf::{GgufValue, TensorSource};
use frink_moe::GluAct;

use super::DFLASH_ARCH;
use crate::draft_shape::{u64_array, DraftShape, ShapeError};

/// Why a DFlash draft cannot be loaded or paired with a target.
#[derive(Debug, thiserror::Error)]
pub enum DFlashError {
    #[error("not a DFlash draft: general.architecture is {0:?}, not \"dflash\"")]
    NotDFlash(Option<String>),
    #[error("the DFlash draft is missing metadata key '{0}'")]
    MissingKey(String),
    #[error("the DFlash draft is missing tensor '{0}'")]
    MissingTensor(String),
    #[error(
        "this DFlash draft is {0}, which frink does not build yet (llama.cpp's dflash.cpp \
         runs a different graph for it); use a plain DFlash or DFlash2 draft"
    )]
    Unsupported(String),
    #[error("this DSpark draft has no confidence head, so it cannot stop below a probability; set --spec-draft-p-min 0")]
    NoConfidence,
    #[error("the DFlash draft does not fit its target: {0}")]
    Mismatch(String),
    #[error(transparent)]
    Load(#[from] crate::loader::LoadError),
    #[error(transparent)]
    Taps(#[from] crate::decoder::LayerTapError),
}

impl From<ShapeError> for DFlashError {
    fn from(e: ShapeError) -> Self {
        match e {
            ShapeError::Missing(key) => Self::MissingKey(key),
            ShapeError::Unsupported(what) => Self::Unsupported(what),
        }
    }
}

/// Which head reads a block's output (`llama_model_dflash::variant`),
/// told by its tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlashHead {
    /// The likeliest token at each position.
    DFlash,
    /// A selector over the candidates of the block.
    DFlash2,
    /// A Markov head, and optionally a confidence head.
    DSpark,
}

impl DFlashHead {
    pub fn of(file: &impl TensorSource) -> Self {
        let has = |name| file.find_tensor(name).is_some();
        if has("markov_w1.weight") {
            Self::DSpark
        } else if has("selector_hidden.weight") {
            Self::DFlash2
        } else {
            Self::DFlash
        }
    }

    /// The name of its drafts.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DFlash => "DFlash",
            Self::DFlash2 => "DFlash2",
            Self::DSpark => "DSpark",
        }
    }
}

/// A DFlash draft's shape, as `dflash.cpp` reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct DFlashConfig {
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    /// Leading dimensions of each head that rotate (NeoX layout).
    pub n_rot: usize,
    pub head: DFlashHead,
    /// `dflash.sample_from_anchor`: the anchor's own row drafts the first
    /// token. Only a DSpark draft can say so, and it does unless told
    /// otherwise.
    pub sample_from_anchor: bool,
    /// `dflash.block_size`: the trained block, anchor included.
    pub block_size: usize,
    /// `dflash.conv_kernel_size` / `conv_group_size`, both zero for a
    /// DFlash1 draft.
    pub conv_kernel: usize,
    pub conv_group: usize,
    /// `dflash.selector_rank` / `selector_top_k`, zero without a
    /// selector (DFlash1).
    pub selector_rank: usize,
    pub selector_top_k: usize,
    /// Target layers whose INPUT the draft reads, ascending
    /// (`dflash.target_layers`, already the HF ids plus one).
    pub target_layers: Vec<usize>,
    /// `attention.sliding_window` and the per-layer pattern, when set.
    pub sliding_window: Option<usize>,
    pub swa_layers: Vec<bool>,
    /// `dflash.attention.causal`; false unless the file says otherwise
    /// (`common_speculative_impl_draft_dflash`, `causal_attn`).
    pub causal: bool,
    pub mask_token: usize,
    /// `1/sqrt(head_dim)` unless `attention.scale` sets it.
    pub kq_scale: f32,
    pub embedding_scale: Option<f32>,
    pub value_scale: Option<f32>,
    pub logit_scale: Option<f32>,
    pub final_logit_softcap: Option<f32>,
    /// `selector_softcap_after_correction`: the softcap bounds the
    /// selector's scores rather than the logits they start from
    /// (`dflash2.cpp:180`).
    pub softcap_scores: bool,
    /// The gated FFN's activation (`hidden_activation`,
    /// `dflash.cpp:14-26`).
    pub act: GluAct,
    /// Which layers rotate (`attention.rope_pattern`, `:97`; all of them
    /// without the key).
    pub rope_layers: Vec<bool>,
    /// `-fa` (`frink_core::attention::FlashAttn`), set by the front end
    /// with the target's. The draft's K and V are f32 whatever `-ctk`
    /// and `-ctv` say.
    pub flash_attn: frink_core::attention::FlashAttn,
}

fn key(name: &str) -> String {
    format!("{DFLASH_ARCH}.{name}")
}

fn opt_u64(file: &impl TensorSource, name: &str) -> Option<usize> {
    file.metadata_u64(&key(name)).map(|v| v as usize)
}

fn opt_f32(file: &impl TensorSource, name: &str) -> Option<f32> {
    file.metadata_f32(&key(name))
}

impl DFlashConfig {
    /// Reads the draft's hyperparameters, refusing every variant whose
    /// graph `dflash.cpp` builds differently from the one here.
    pub fn from_gguf(file: &impl TensorSource) -> Result<Self, DFlashError> {
        let arch = file.metadata_str("general.architecture");
        if arch != Some(DFLASH_ARCH) {
            return Err(DFlashError::NotDFlash(arch.map(str::to_string)));
        }

        // dflash.cpp:66-111: a hyper-connected DeepSeek-V4 backbone.
        if opt_u64(file, "hyper_connection.count").unwrap_or(0) > 0 {
            return Err(DFlashError::Unsupported(
                "a DSpark draft with a DeepSeek-V4 backbone".into(),
            ));
        }
        // dflash.cpp:36-48: a LiLiCorr head.
        if file.metadata("lilicorr.hidden_size").is_some() {
            return Err(DFlashError::Unsupported("a LiLiCorr draft".into()));
        }
        // dflash.cpp:87: a Mistral Large 4 backbone.
        if file.metadata(&key("attention.kv_lora_rank")).is_some() {
            return Err(DFlashError::Unsupported(
                "a DSpark draft with a Mistral Large 4 backbone".into(),
            ));
        }
        // speculative.cpp, `target_feature_tap`: what a layer's input is
        // read from. `attn_input` is the stream past the attention norm.
        match file.metadata_str(&key("target_feature_tap")) {
            None | Some("layer_input") => {}
            Some(tap) => {
                return Err(DFlashError::Unsupported(format!(
                    "a draft that reads the target's {tap}"
                )))
            }
        }
        // dspark.cpp: a head that carries a state along the block.
        if file.metadata_bool(&key("has_markov_context")) == Some(true)
            || file.find_tensor("joint_proj.weight").is_some()
        {
            return Err(DFlashError::Unsupported(
                "a DSpark draft with a recurrent Markov head".into(),
            ));
        }
        let head = DFlashHead::of(file);
        let sample_from_anchor = head == DFlashHead::DSpark
            && file
                .metadata_bool(&key("sample_from_anchor"))
                .unwrap_or(true);
        let act = match file.metadata_str(&key("hidden_activation")) {
            None | Some("silu") => GluAct::Swiglu,
            Some("gelu") => GluAct::GegluErf,
            Some("gelu_pytorch_tanh") => GluAct::Geglu,
            Some(other) => {
                return Err(DFlashError::Unsupported(format!(
                    "a draft with the {other} activation"
                )))
            }
        };
        // dflash.cpp:29 and llama-model.cpp:3670: sections make it M-RoPE.
        if u64_array(file, &key("rope.dimension_sections"))
            .is_some_and(|s| s.iter().any(|&v| v != 0))
        {
            return Err(DFlashError::Unsupported(
                "a draft for an M-RoPE target (rope sections)".into(),
            ));
        }
        let DraftShape {
            n_embd,
            n_layer,
            n_head,
            n_head_kv,
            head_dim,
            n_ff,
            rms_eps,
            rope_theta,
            n_rot,
            target_layers,
        } = DraftShape::read(file, DFLASH_ARCH)?;

        // `common_speculative_impl_draft_dflash`: 16 when the key is absent.
        let block_size = opt_u64(file, "block_size").unwrap_or(16);
        let conv_kernel = opt_u64(file, "conv_kernel_size").unwrap_or(0);
        let conv_group = opt_u64(file, "conv_group_size").unwrap_or(0);
        let selector_rank = opt_u64(file, "selector_rank").unwrap_or(0);
        let selector_top_k = opt_u64(file, "selector_top_k").unwrap_or(0);
        if block_size < 2 {
            return Err(DFlashError::Unsupported(format!(
                "a draft with block size {block_size}"
            )));
        }
        let has_conv = conv_kernel > 0 && conv_group > 0;
        // dflash.cpp:160-161.
        if has_conv && n_embd % conv_group != 0 {
            return Err(DFlashError::Unsupported(format!(
                "a draft whose hidden size {n_embd} is not a multiple of its conv group {conv_group}"
            )));
        }

        // dflash.cpp:117-121: a window needs its per-layer pattern.
        let sliding_window = opt_u64(file, "attention.sliding_window").filter(|&w| w > 0);
        let swa_layers = match sliding_window {
            None => vec![false; n_layer],
            Some(_) => match file.metadata(&key("attention.sliding_window_pattern")) {
                Some(GgufValue::Array(items)) if items.len() == n_layer => {
                    items.iter().map(|v| v.as_bool().unwrap_or(false)).collect()
                }
                _ => {
                    return Err(DFlashError::MissingKey(key(
                        "attention.sliding_window_pattern",
                    )))
                }
            },
        };

        let rope_layers = crate::rope_layers::read_rope_mask(
            file,
            DFLASH_ARCH,
            &key("attention.rope_pattern"),
            crate::rope_layers::RopePatternRead::KeyOrArray,
            n_layer,
            n_layer,
        )?
        .map_or_else(|| vec![true; n_layer], |mask| mask.to_vec());

        let causal = file
            .metadata_bool(&key("attention.causal"))
            .unwrap_or(false);
        let mask_token = file
            .metadata_u64("tokenizer.ggml.mask_token_id")
            .ok_or_else(|| DFlashError::MissingKey("tokenizer.ggml.mask_token_id".into()))?
            as usize;

        let nonzero = |v: Option<f32>| v.filter(|&x| x != 0.0);
        Ok(Self {
            n_embd,
            n_layer,
            n_head,
            n_head_kv,
            head_dim,
            n_ff,
            rms_eps,
            rope_theta,
            n_rot,
            head,
            sample_from_anchor,
            block_size,
            conv_kernel: if has_conv { conv_kernel } else { 0 },
            conv_group: if has_conv { conv_group } else { 0 },
            selector_rank,
            selector_top_k,
            target_layers,
            sliding_window,
            swa_layers,
            causal,
            mask_token,
            kq_scale: nonzero(opt_f32(file, "attention.scale"))
                .unwrap_or(1.0 / (head_dim as f32).sqrt()),
            embedding_scale: nonzero(opt_f32(file, "embedding_scale")),
            value_scale: nonzero(opt_f32(file, "attention.value_scale")),
            logit_scale: nonzero(opt_f32(file, "logit_scale")),
            final_logit_softcap: opt_f32(file, "final_logit_softcapping").filter(|&x| x > 0.0),
            softcap_scores: file
                .metadata_bool(&key("selector_softcap_after_correction"))
                .unwrap_or(false),
            act,
            rope_layers,
            flash_attn: Default::default(),
        })
    }

    /// DFlash2: the selector walks the block (`dflash.cpp:1111`).
    pub fn has_selector(&self) -> bool {
        self.selector_rank > 0 && self.selector_top_k > 0
    }

    /// The first row of a block that drafts: the anchor's own fills a slot
    /// without drafting (`speculative.cpp:1099`), unless the draft samples
    /// from it.
    pub fn first_draft_row(&self) -> usize {
        usize::from(!self.sample_from_anchor)
    }

    /// Most tokens one block can draft.
    pub fn max_draft(&self) -> usize {
        self.block_size - self.first_draft_row()
    }

    /// Values per position the draft reads from the target.
    pub fn target_features(&self, target_hidden: usize) -> usize {
        self.target_layers.len() * target_hidden
    }
}
