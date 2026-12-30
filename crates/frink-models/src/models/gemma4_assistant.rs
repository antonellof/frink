//! `gemma4-assistant`, Gemma 4's drafter (`src/models/gemma4-assistant.cpp`),
//! run as `-md FILE --spec-type draft-mtp` beside its target.
//!
//! # The graph
//!
//! Gemma 4's layers with no K, no V and no cache. Everything it knows of the
//! text it reads from the target:
//!
//! ```text
//! x      = pre_projection([target's embedding of the token * sqrt(n) | h])
//! x      = layer(x)       Q alone, over the K/V of the target's last
//!                         sliding or last full layer
//! logits = token_embd . norm(x)
//! h'     = post_projection(norm(x))
//! ```
//!
//! `h` is the target's row after its final norm for the token before the
//! anchor, and `h'` for a token drafted here.
//!
//! # The loop
//!
//! `common_speculative_impl_draft_mtp` with `is_mem_shared`: nothing to
//! follow the target with, and every token of a block decoded at the
//! anchor's position, over the positions before it. The anchor is in no
//! cache, so a sliding layer sees one row less than its window.
//!
//! # What is refused by name
//!
//! A target whose width, vocabulary, window or K/V heads are not the ones
//! the file was made for, and a target on Metal, whose K/V and hidden rows
//! stay on the device.
//!
//! Evidence: `tests/gemma4_assistant_graphs.rs`, against libllama.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;

use frink_core::cache::KvCache;
use frink_core::matmul::rms_norm;
use frink_core::par;
use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::ShardedGguf;

use crate::gemma4_engine::{Gemma4Engine, Gemma4Hparams, Gemma4LayerWeights};
use crate::gemma4_gguf_loader::{load_layer, load_rope_freqs, read_layer_hparams};
use crate::gemma4_sequence::ASSISTANT_TAP;
use crate::loader::{assert_every_tensor_consumed, load_f32_vec, load_weight_matrix, LoadError};
use crate::ngram_draft::choice::{DraftFile, DraftModelType, SpecChoice};
use crate::speculative::Drafter;
use crate::stream_head::{likeliest, KEPT_ROWS};

pub const GEMMA4_ASSISTANT_ARCH: &str = "gemma4-assistant";

/// Read upstream (`gemma4-assistant.cpp:3-19`) and not optional there. The
/// shared reader has a default for the first two.
const REQUIRED: [&str; 5] = [
    "attention.layer_norm_rms_epsilon",
    "attention.key_length_swa",
    "attention.value_length_swa",
    "embedding_length_out",
    "nextn_predict_layers",
];

fn refused(why: impl Into<String>) -> LoadError {
    LoadError::UnsupportedFeature(GEMMA4_ASSISTANT_ARCH.into(), why.into())
}

/// The drafter's weights, shared by every [`Gemma4AssistantDrafter`].
pub struct Gemma4Assistant {
    hp: Gemma4Hparams,
    /// The target's width.
    backbone: usize,
    pre: WeightMatrix,
    post: WeightMatrix,
    layers: Vec<Gemma4LayerWeights>,
    rope_freqs: Option<Vec<f32>>,
    output_norm: Vec<f32>,
    /// `token_embd`: the head alone reads it.
    head: WeightMatrix,
}

impl Gemma4Assistant {
    /// Loads the file at `path` for `target`.
    pub fn load(path: impl AsRef<Path>, target: &Gemma4Engine) -> Result<Self, LoadError> {
        let file = ShardedGguf::open(path.as_ref())?;
        let arch = file.metadata_str("general.architecture").unwrap_or("");
        if arch != GEMMA4_ASSISTANT_ARCH {
            return Err(refused(format!(
                "a Gemma 4 drafts with a {GEMMA4_ASSISTANT_ARCH} file, and this one is {arch:?}"
            )));
        }
        let head = Self::read(&file)?;
        head.check_target(target)?;
        Ok(head)
    }

    fn read(file: &ShardedGguf) -> Result<Self, LoadError> {
        let key = |name: &str| format!("{GEMMA4_ASSISTANT_ARCH}.{name}");
        if let Some(name) = REQUIRED.iter().find(|k| file.metadata(&key(k)).is_none()) {
            return Err(LoadError::MissingHparam(key(name)));
        }
        let number = |name: &str| file.metadata_u64(&key(name)).map(|v| v as usize);
        let count = |name: &str| number(name).ok_or_else(|| LoadError::MissingHparam(key(name)));
        let n_layer = count("block_count")?;
        // The layer loops run to `n_layer_nextn`, and the converter writes
        // every block as one.
        let nextn = count("nextn_predict_layers")?;
        if n_layer == 0 || nextn != n_layer {
            return Err(refused(format!(
                "nextn_predict_layers is {nextn} of {n_layer} blocks, and llama.cpp reads the \
                 file's blocks as that many heads"
            )));
        }
        let mut hp = read_layer_hparams(file, GEMMA4_ASSISTANT_ARCH.into(), n_layer, n_layer)?;
        hp.n_layer_kv_from_start = 0;
        for (value, head) in [
            ("attention.value_length", hp.head_dim_full),
            ("attention.value_length_swa", hp.head_dim_swa),
        ] {
            if number(value).is_some_and(|v| v != head) {
                return Err(refused(format!(
                    "{value} is not the key length {head}, which gemma4-assistant.cpp:24-29 \
                     require"
                )));
            }
        }
        if hp.sliding_window < 2 {
            return Err(refused(
                "a sliding window of less than 2 leaves nothing to read before the anchor",
            ));
        }
        let backbone = count("embedding_length_out")?;
        if backbone == hp.hidden_dim {
            return Err(refused(
                "embedding_length_out is the file's own width, and gemma4-assistant.cpp:30 wants \
                 the target's",
            ));
        }

        let n = hp.hidden_dim;
        let matrix = |name: &str, rows: usize, cols: usize| {
            let m = load_weight_matrix(file, name)?;
            fits(name, &m, rows, cols)?;
            Ok::<_, LoadError>(m)
        };
        let head = crate::required_tensors::load_output_head(
            file,
            GEMMA4_ASSISTANT_ARCH,
            crate::required_tensors::output_head(GEMMA4_ASSISTANT_ARCH),
        )?;
        fits("token_embd.weight", &head, head.rows(), n)?;
        let pre = matrix("nextn.pre_projection.weight", n, 2 * backbone)?;
        let post = matrix("nextn.post_projection.weight", backbone, n)?;
        let rope_freqs = load_rope_freqs(file, &hp)?;
        let output_norm = load_f32_vec(file, "output_norm.weight")?;
        let layers = (0..n_layer)
            .map(|il| {
                let layer = load_layer(file, &hp, il)?;
                check_layer(&hp, il, &layer)?;
                Ok(layer)
            })
            .collect::<Result<_, LoadError>>()?;
        // The masked embedding's two tensors with it, on which llama.cpp
        // throws: it creates them without a shape (`:39-40`).
        assert_every_tensor_consumed(file)?;
        Ok(Self {
            hp,
            backbone,
            pre,
            post,
            layers,
            rope_freqs,
            output_norm,
            head,
        })
    }

    /// The drafter that `choice` and `-md` name for `target`, `None` where
    /// only n-grams draft.
    pub fn chosen(
        choice: &SpecChoice,
        draft_path: Option<&str>,
        target: &Gemma4Engine,
    ) -> Result<Option<Self>, String> {
        if target.batched_prefill_here() {
            return Err(
                "a Gemma 4 on Metal is not drafted for yet: its K/V and its hidden rows stay on \
                 the device, where neither the drafter nor a rejection reaches them. Run it with \
                 -ngl 0, or without the draft"
                    .into(),
            );
        }
        let named = match draft_path {
            Some(path) => {
                let file = ShardedGguf::open(path).map_err(|e| format!("{path}: {e}"))?;
                Some(choice.model_type(path, DraftFile::of(&file))?)
            }
            None => choice.model,
        };
        match (named, draft_path) {
            (None, _) => Ok(None),
            (Some(DraftModelType::Mtp), Some(path)) => Self::load(path, target)
                .map(Some)
                .map_err(|e| format!("{path}: {e}")),
            (Some(DraftModelType::Mtp), None) => Err(format!(
                "a Gemma 4 file has no MTP head of its own; its drafter is a \
                 {GEMMA4_ASSISTANT_ARCH} file, given with -md"
            )),
            (Some(other), _) => Err(format!(
                "{} is not implemented for the Gemma 4 engine, which drafts with a \
                 {GEMMA4_ASSISTANT_ARCH} file (-md FILE --spec-type draft-mtp) and the ngram \
                 types; refusing rather than decoding without the draft",
                other.flag()
            )),
        }
    }

    /// Whether this file was made for `target`: its width and vocabulary,
    /// and two last layers whose K/V these layers can read.
    pub fn check_target(&self, target: &Gemma4Engine) -> Result<(), LoadError> {
        let (own, of) = (&self.hp, &target.hp);
        let last_two =
            of.n_layer >= 2 && of.is_swa_layer(of.n_layer - 2) && !of.is_swa_layer(of.n_layer - 1);
        if !last_two {
            return Err(refused(
                "it reads the target's last sliding layer and its last full one as the last two, \
                 and this target does not end in them",
            ));
        }
        let vocab = target.weights.output_head.rows();
        for (what, own, of) in [
            ("a target width", self.backbone, of.hidden_dim),
            ("a vocabulary", self.head.rows(), vocab),
            ("a sliding window", own.sliding_window, of.sliding_window),
            ("a number of K/V heads", own.n_kv_heads, of.n_kv_heads),
            ("a full head width", own.head_dim_full, of.head_dim_full),
            ("a sliding head width", own.head_dim_swa, of.head_dim_swa),
        ] {
            if own != of {
                return Err(refused(format!(
                    "it was made for {what} of {own}, and the target's is {of}"
                )));
            }
        }
        Ok(())
    }

    /// `token` beside `h`, over the first `pos` positions of the target:
    /// the logits, and the row the next drafted token is read beside.
    fn forward(
        &self,
        target: &Gemma4Engine,
        kv: &SharedKv,
        token: usize,
        h: &[f32],
        pos: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let hp = &self.hp;
        // The target's table, scaled by the target's width.
        let mut pair = target.embed_scaled(token);
        pair.extend_from_slice(h);
        let mut hidden = self.pre.apply(&pair);
        let graph = target.flash_attn.graph(false, target.kv_dtype.into(), 1);
        for (il, layer) in self.layers.iter().enumerate() {
            let (_, q) = layer.queries(hp, self.rope_freqs.as_deref(), &hidden, il, pos);
            let slides = hp.is_swa_layer(il);
            let cache = if slides { &kv.sliding } else { &kv.full };
            let values = pos * hp.n_kv_heads * hp.head_dim(il);
            let rows = (
                cache.k_rows().slice(0..values),
                cache.v_rows().slice(0..values),
            );
            // The window counts the query's own position, which has no row.
            let window = slides.then(|| hp.sliding_window - 1);
            let attn_out = hp.attend(il, &q, rows, window, graph);
            hidden = layer.after_attention(hp, hidden, &attn_out);
            layer.scale_output(&mut hidden);
        }
        let row = rms_norm(&hidden, &self.output_norm, hp.rms_norm_eps);
        (self.head.apply(&row), self.post.apply(&row))
    }
}

fn fits(name: &str, m: &WeightMatrix, rows: usize, cols: usize) -> Result<(), LoadError> {
    if (m.rows(), m.cols()) == (rows, cols) {
        return Ok(());
    }
    Err(refused(format!(
        "{name} is {} by {}, and the file's keys make it {rows} by {cols}",
        m.rows(),
        m.cols()
    )))
}

fn check_layer(hp: &Gemma4Hparams, il: usize, layer: &Gemma4LayerWeights) -> Result<(), LoadError> {
    let name = |part: &str| format!("blk.{il}.{part}.weight");
    if layer.out_scale.is_none() {
        // Required here, where the target's graph may do without.
        return Err(refused(format!("{} is absent", name("layer_output_scale"))));
    }
    if layer.attn.k_proj.is_some() || layer.attn.v_proj.is_some() {
        return Err(refused(format!(
            "blk.{il} has a K or V of its own, which llama.cpp never reads"
        )));
    }
    let (n, heads, ffn) = (hp.hidden_dim, hp.n_heads * hp.head_dim(il), hp.ffn_dim(il));
    for (part, m, rows, cols) in [
        ("attn_q", &layer.attn.q_proj, heads, n),
        ("attn_output", &layer.attn.o_proj, n, heads),
        ("ffn_gate", &layer.ffn_gate, ffn, n),
        ("ffn_up", &layer.ffn_up, ffn, n),
        ("ffn_down", &layer.ffn_down, n, ffn),
    ] {
        fits(&name(part), m, rows, cols)?;
    }
    Ok(())
}

/// The target's K/V of the two layers, as it stores them.
struct SharedKv {
    sliding: KvCache,
    full: KvCache,
}

impl SharedKv {
    fn both(&mut self) -> [&mut KvCache; 2] {
        [&mut self.sliding, &mut self.full]
    }
}

/// One sequence's drafts from a [`Gemma4Assistant`].
pub struct Gemma4AssistantDrafter<'e> {
    head: Arc<Gemma4Assistant>,
    /// For its token table and how it attends.
    target: &'e Gemma4Engine,
    kv: SharedKv,
    /// Positions the target decoded and showed.
    len: usize,
    /// The target's rows after its final norm at the newest of them.
    rows: VecDeque<Vec<f32>>,
    /// The target went on from a position it never showed.
    lost: bool,
    n_max: usize,
    p_min: f32,
}

impl<'e> Gemma4AssistantDrafter<'e> {
    /// `target` is the one `head` was loaded for. Drafts up to `n_max`
    /// tokens a round, and stops at one the drafter gives less than `p_min`.
    pub fn new(
        head: Arc<Gemma4Assistant>,
        target: &'e Gemma4Engine,
        n_max: usize,
        p_min: f32,
    ) -> Self {
        let hp = &target.hp;
        let cache = |width| KvCache::new(hp.n_kv_heads, width).with_dtype(target.kv_dtype);
        Self {
            kv: SharedKv {
                sliding: cache(hp.head_dim_swa),
                full: cache(hp.head_dim_full),
            },
            head,
            target,
            len: 0,
            rows: VecDeque::new(),
            lost: false,
            n_max,
            p_min,
        }
    }

    /// The target took back everything from position `len` on.
    pub fn rollback(&mut self, len: usize) {
        if len < self.len {
            for cache in self.kv.both() {
                cache.truncate(len);
            }
            self.rows
                .truncate(self.rows.len().saturating_sub(self.len - len));
            self.len = len;
        }
    }

    /// Drafts after `anchor`, the token at `anchor_pos`, each token with
    /// its logit. Whether the target has decoded the anchor or not, only
    /// what is before it is read.
    pub fn draft_after(
        &mut self,
        anchor: usize,
        anchor_pos: usize,
        max_len: usize,
    ) -> Vec<(usize, f32)> {
        let budget = self.n_max.min(max_len);
        // Rows shown at or past the anchor, none of them read.
        let ahead = self.len.checked_sub(anchor_pos);
        let before = ahead.and_then(|ahead| self.rows.iter().rev().nth(ahead));
        let mut draft = Vec::new();
        let (Some(before), false) = (before, self.lost) else {
            return draft;
        };
        let (mut token, mut h) = (anchor, before.clone());
        while draft.len() < budget {
            let logits;
            (logits, h) = par::on_workers(|| {
                self.head
                    .forward(self.target, &self.kv, token, &h, anchor_pos)
            });
            let Some(next) = likeliest(&logits, self.p_min) else {
                break;
            };
            token = next.0;
            draft.push(next);
        }
        draft
    }
}

impl Drafter for Gemma4AssistantDrafter<'_> {
    fn propose(&mut self, history: &[usize], _target_hidden: &[f32], max_len: usize) -> Vec<usize> {
        let Some(&anchor) = history.last() else {
            return Vec::new();
        };
        let draft = self.draft_after(anchor, self.len, max_len);
        draft.into_iter().map(|(token, _)| token).collect()
    }

    fn target_layers(&self) -> &[usize] {
        &[ASSISTANT_TAP]
    }

    fn observe_target(&mut self, start_pos: usize, tokens: &[usize], features: &[Vec<f32>]) {
        debug_assert_eq!(tokens.len(), features.len());
        self.lost |= start_pos > self.len;
        if self.lost {
            return;
        }
        self.rollback(start_pos);
        for row in features {
            let (hidden, mut kv) = row.split_at(self.head.backbone);
            for cache in self.kv.both() {
                let width = cache.k_width();
                let (k, rest) = kv.split_at(width);
                let (v, rest) = rest.split_at(width);
                cache
                    .push(k, v)
                    .expect("unbounded KvCache growth is infallible");
                kv = rest;
            }
            self.rows.push_back(hidden.to_vec());
        }
        let stale = self.rows.len().saturating_sub(KEPT_ROWS);
        self.rows.drain(..stale);
        self.len = start_pos + tokens.len();
    }
}
