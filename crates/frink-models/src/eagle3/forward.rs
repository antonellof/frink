//! The draft's weights and its two passes (`eagle3.cpp`): the encoder over
//! the target's layers and the one decoder layer.

use std::borrow::Cow;
use std::ops::Deref;
use std::sync::Arc;

use frink_core::attention::{
    apply_rope_interleaved, apply_rope_interleaved_with_freq_factors, causal_gqa_attention_row,
    FlashAttn, Score,
};
use frink_core::kv_store::{KvDtype, KvTypes};
use frink_core::matmul::rms_norm;
use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::{GgmlType, ShardedGguf, TensorSource};
use frink_moe::GluAct;

use super::{Eagle3Error, EAGLE3_ARCH};
use crate::decoder::Decoder;
use crate::draft_shape::{DraftShape, HeadKv};
use crate::loader::{load_f32_vec, load_weight_matrix};
use crate::stream_head::StreamHead;

/// A loaded EAGLE-3 draft, shared by every drafter over it.
pub struct Eagle3Draft {
    shape: DraftShape,
    norm_before_residual: bool,
    /// Over the three layers together, before `fc`.
    enc_norm: Option<Vec<f32>>,
    fc: WeightMatrix,
    /// The token's half of the attention input, and the row's.
    embd_norm: Vec<f32>,
    row_norm: Vec<f32>,
    wq: WeightMatrix,
    wk: WeightMatrix,
    wv: WeightMatrix,
    wo: WeightMatrix,
    ffn_norm: Vec<f32>,
    gate: WeightMatrix,
    up: WeightMatrix,
    down: WeightMatrix,
    output_norm: Vec<f32>,
    /// `None`: the target's.
    tok_embd: Option<WeightMatrix>,
    output: Option<WeightMatrix>,
    /// The target's token for each of the draft's, where it has fewer.
    d2t: Option<Vec<usize>>,
    rope_factors: Option<Vec<f32>>,
    /// `-fa`, the target's.
    flash_attn: FlashAttn,
}

impl Eagle3Draft {
    /// Loads the draft at `path`. Every tensor it carries is read or
    /// refused: one left over would be part of a graph frink is not
    /// running.
    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self, Eagle3Error> {
        let file = ShardedGguf::open(path).map_err(crate::loader::LoadError::from)?;
        let arch = file.metadata_str("general.architecture");
        if arch != Some(EAGLE3_ARCH) {
            return Err(Eagle3Error::NotEagle3(arch.map(str::to_string)));
        }
        let shape = DraftShape::read(&file, EAGLE3_ARCH)?;
        if shape.n_layer != 1 {
            let what = format!("one of {} layers", shape.n_layer);
            return Err(Eagle3Error::Unsupported(what));
        }
        if shape.target_layers.len() != 3 {
            let what = format!("one that reads {} target layers", shape.target_layers.len());
            return Err(Eagle3Error::Unsupported(what));
        }
        let key = |name: &str| format!("{EAGLE3_ARCH}.{name}");
        let width = key("target_hidden_size");
        let target_width = file
            .metadata_u64(&width)
            .ok_or(Eagle3Error::MissingKey(width))? as usize;
        let flag = |name: &str| file.metadata_bool(&key(name)).unwrap_or(false);

        let has = |name: &str| file.find_tensor(name).is_some();
        let vector = |name: &str, len: usize| -> Result<Vec<f32>, Eagle3Error> {
            let v = load_f32_vec(&file, name)?;
            fits(name, (v.len(), 1), (len, 1))?;
            Ok(v)
        };
        let DraftShape {
            n_embd,
            head_dim,
            n_ff,
            ..
        } = shape;
        let (qw, kvw) = (shape.n_head * head_dim, shape.n_head_kv * head_dim);
        let features = 3 * target_width;
        let enc_norm = flag("norm_before_fc")
            .then(|| vector("enc.output_norm.weight", features))
            .transpose()?;
        let embd_norm = vector("blk.0.attn_norm.weight", n_embd)?;
        let row_norm = vector("blk.0.attn_norm_2.weight", n_embd)?;
        let ffn_norm = vector("blk.0.ffn_norm.weight", n_embd)?;
        let output_norm = vector("output_norm.weight", n_embd)?;

        let matrix = |name: &str, rows: usize, cols: usize| -> Result<_, Eagle3Error> {
            let m = load_weight_matrix(&file, name)?;
            fits(name, (m.rows(), m.cols()), (rows, cols))?;
            Ok(m)
        };
        let fc = matrix("fc.weight", n_embd, features)?;
        let wq = matrix("blk.0.attn_q.weight", qw, 2 * n_embd)?;
        let wk = matrix("blk.0.attn_k.weight", kvw, 2 * n_embd)?;
        let wv = matrix("blk.0.attn_v.weight", kvw, 2 * n_embd)?;
        let wo = matrix("blk.0.attn_output.weight", n_embd, qw)?;
        let gate = matrix("blk.0.ffn_gate.weight", n_ff, n_embd)?;
        let up = matrix("blk.0.ffn_up.weight", n_ff, n_embd)?;
        let down = matrix("blk.0.ffn_down.weight", n_embd, n_ff)?;

        let optional = |name: &str| -> Result<Option<WeightMatrix>, Eagle3Error> {
            if !has(name) {
                return Ok(None);
            }
            let m = load_weight_matrix(&file, name)?;
            fits(name, (m.rows(), m.cols()), (m.rows(), n_embd))?;
            Ok(Some(m))
        };
        let tok_embd = optional("token_embd.weight")?;
        let output = optional("output.weight")?;
        let d2t = has("d2t").then(|| token_map(&file)).transpose()?;
        let rope_factors = has("rope_freqs.weight")
            .then(|| vector("rope_freqs.weight", shape.n_rot / 2))
            .transpose()?;
        let unread = file.unconsumed_tensors();
        if !unread.is_empty() {
            let what = format!(
                "one with tensors frink does not read ({})",
                unread.join(", ")
            );
            return Err(Eagle3Error::Unsupported(what));
        }
        Ok(Eagle3Draft {
            norm_before_residual: flag("norm_before_residual"),
            shape,
            enc_norm,
            fc,
            embd_norm,
            row_norm,
            wq,
            wk,
            wv,
            wo,
            ffn_norm,
            gate,
            up,
            down,
            output_norm,
            tok_embd,
            output,
            d2t,
            rope_factors,
            flash_attn: FlashAttn::default(),
        })
    }

    /// Sets `-fa`, the target's, on a draft just loaded.
    pub fn with_flash_attn(mut self, flash_attn: FlashAttn) -> Self {
        self.flash_attn = flash_attn;
        self
    }

    /// The target layers whose input this draft reads.
    pub fn target_layers(&self) -> &[usize] {
        &self.shape.target_layers
    }

    /// Checks the draft against the target it will draft for, before
    /// anything runs.
    pub fn check_target(&self, target: &Decoder) -> Result<(), Eagle3Error> {
        let mismatch = |what: String| Err(Eagle3Error::Mismatch(what));
        let width = target.config.hidden_dim;
        if self.fc.cols() != 3 * width {
            return mismatch(format!(
                "it reads layers {} wide, and the target's are {width}",
                self.fc.cols() / 3
            ));
        }
        let vocab = target.output_head.rows();
        let embd = self.tok_embd.as_ref().unwrap_or(&target.embedding);
        let head = self.output.as_ref().unwrap_or(&target.output_head);
        let n_embd = self.shape.n_embd;
        if embd.cols() != n_embd || head.cols() != n_embd {
            return mismatch(format!(
                "it is {n_embd} wide, and the token table and output head it reads are {} and {}",
                embd.cols(),
                head.cols()
            ));
        }
        let drafts = self.d2t.as_ref().map_or(vocab, Vec::len);
        let outside = self.d2t.iter().flatten().any(|&token| token >= vocab);
        if embd.rows() < vocab || head.rows() != drafts || outside {
            return mismatch(format!(
                "it reads {} tokens and drafts {}, and the target has {vocab}",
                embd.rows(),
                head.rows()
            ));
        }
        let last = target.config.n_layers;
        if self.target_layers().contains(&last) {
            return Err(Eagle3Error::Unsupported(format!(
                "one that reads the stream after the target's last layer ({last})"
            )));
        }
        Ok(target.check_layer_taps(self.target_layers())?)
    }

    fn norm_rows(&self, rows: &[f32], weight: &[f32]) -> Vec<f32> {
        let eps = self.shape.rms_eps;
        rows.chunks(weight.len())
            .flat_map(|row| rms_norm(row, weight, eps))
            .collect()
    }

    /// One row of Q or K, each head turned to `pos`.
    fn rotate(&self, row: &mut [f32], pos: usize) {
        let DraftShape {
            head_dim,
            n_rot,
            rope_theta,
            ..
        } = self.shape;
        for head in row.chunks_mut(head_dim) {
            let head = &mut head[..n_rot];
            match &self.rope_factors {
                Some(f) => apply_rope_interleaved_with_freq_factors(head, pos, rope_theta, f),
                None => apply_rope_interleaved(head, pos, rope_theta),
            }
        }
    }

    /// The decoder layer over `n` pairs at positions `kv`'s length on:
    /// their rows before the output norm.
    fn layer(&self, embds: &[f32], rows: &[f32], n: usize, kv: &mut HeadKv) -> Vec<f32> {
        let s = &self.shape;
        let e = s.n_embd;
        let (qw, kvw) = (s.n_head * s.head_dim, s.n_head_kv * s.head_dim);
        let start = kv.k.len() / kvw;
        let row_norm = self.norm_rows(rows, &self.row_norm);
        let pairs: Vec<f32> = self
            .norm_rows(embds, &self.embd_norm)
            .chunks(e)
            .zip(row_norm.chunks(e))
            .flat_map(|(embd, row)| embd.iter().chain(row).copied())
            .collect();

        let mut q = self.wq.apply_batch(&pairs, n);
        let mut k = self.wk.apply_batch(&pairs, n);
        for (i, (q, k)) in q.chunks_mut(qw).zip(k.chunks_mut(kvw)).enumerate() {
            self.rotate(q, start + i);
            self.rotate(k, start + i);
        }
        kv.k.extend_from_slice(&k);
        kv.v.extend(self.wv.apply_batch(&pairs, n));

        let scale = 1.0 / (s.head_dim as f32).sqrt();
        let graph = self.flash_attn.graph(false, KvTypes::same(KvDtype::F32), n);
        let attn: Vec<f32> = q
            .chunks(qw)
            .enumerate()
            .flat_map(|(i, q)| {
                let seen = start + i + 1;
                causal_gqa_attention_row(
                    q,
                    &kv.k[..seen * kvw],
                    &kv.v[..seen * kvw],
                    s.n_head,
                    s.n_head_kv,
                    s.head_dim,
                    s.head_dim,
                    seen,
                    None,
                    None,
                    Score::scaled(scale, None),
                    None,
                    graph,
                )
            })
            .collect();
        let residual = if self.norm_before_residual {
            &row_norm
        } else {
            rows
        };
        let mut x = self.wo.apply_batch(&attn, n);
        x.iter_mut().zip(residual).for_each(|(x, r)| *x += r);

        let normed = self.norm_rows(&x, &self.ffn_norm);
        let gate = self.gate.apply_batch(&normed, n);
        let up = self.up.apply_batch(&normed, n);
        let ffn = self.down.apply_batch(&GluAct::Swiglu.apply(&gate, &up), n);
        x.iter_mut().zip(ffn).for_each(|(x, f)| *x += f);
        x
    }
}

/// Refuses a tensor of another shape than the metadata says.
fn fits(name: &str, got: (usize, usize), want: (usize, usize)) -> Result<(), Eagle3Error> {
    if got == want {
        return Ok(());
    }
    Err(Eagle3Error::Unsupported(format!(
        "one whose {name} is {} by {} where its metadata says {} by {}",
        got.0, got.1, want.0, want.1
    )))
}

/// `d2t`, one 64-bit target token per token of the draft.
fn token_map(file: &ShardedGguf) -> Result<Vec<usize>, Eagle3Error> {
    let dtype = file.find_tensor("d2t").map(|info| info.dtype);
    if dtype != Some(GgmlType::I64) {
        let what = format!("one whose d2t is {dtype:?} and not I64");
        return Err(Eagle3Error::Unsupported(what));
    }
    let bytes = file
        .tensor_bytes("d2t")
        .map_err(crate::loader::LoadError::from)?;
    bytes
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().expect("eight bytes")))
        .map(|token| {
            usize::try_from(token).map_err(|_| {
                Eagle3Error::Unsupported(format!("one whose d2t names the token {token}"))
            })
        })
        .collect()
}

/// A draft and the target whose token table and output head it reads where
/// it has none of its own.
#[derive(Clone)]
pub struct Eagle3Head<T> {
    draft: Arc<Eagle3Draft>,
    target: T,
}

impl<T: Deref<Target = Decoder>> Eagle3Head<T> {
    pub fn new(draft: Arc<Eagle3Draft>, target: T) -> Result<Self, Eagle3Error> {
        draft.check_target(&target)?;
        Ok(Eagle3Head { draft, target })
    }
}

impl<T: Deref<Target = Decoder>> StreamHead for Eagle3Head<T> {
    type Kv = HeadKv;

    fn target_layers(&self) -> &[usize] {
        self.draft.target_layers()
    }

    fn width(&self) -> usize {
        self.draft.shape.n_embd
    }

    fn new_kv(&self) -> HeadKv {
        HeadKv::default()
    }

    /// A token's pair stands one position before it.
    fn truncate(&self, kv: &mut HeadKv, len: usize) {
        let s = &self.draft.shape;
        kv.truncate(len.saturating_sub(1), s.n_head_kv * s.head_dim);
    }

    /// The encoder.
    fn target_rows<'a>(&self, features: &'a [Vec<f32>]) -> Cow<'a, [Vec<f32>]> {
        let d = &self.draft;
        let mut flat = features.concat();
        if let Some(norm) = &d.enc_norm {
            flat = d.norm_rows(&flat, norm);
        }
        let rows = d.fc.apply_batch(&flat, features.len());
        Cow::Owned(rows.chunks(d.shape.n_embd).map(<[f32]>::to_vec).collect())
    }

    /// The first token of a sequence has no row before it and is not read;
    /// its own row is zeros, which nothing is drafted from: an anchor
    /// always follows a prompt.
    fn forward<'a>(
        &self,
        tokens: &[usize],
        before: impl Iterator<Item = &'a [f32]>,
        start_pos: usize,
        kv: &mut HeadKv,
    ) -> Vec<Vec<f32>> {
        let d = &self.draft;
        let e = d.shape.n_embd;
        let first = usize::from(start_pos == 0);
        let table = d.tok_embd.as_ref().unwrap_or(&self.target.embedding);
        let read = &tokens[first.min(tokens.len())..];
        let embds: Vec<f32> = read.iter().flat_map(|&t| table.dequant_row(t)).collect();
        let rows: Vec<f32> = before.skip(first).flatten().copied().collect();
        let mut out = vec![vec![0.0; e]; tokens.len() - read.len()];
        if !read.is_empty() {
            let h = d.layer(&embds, &rows, read.len(), kv);
            out.extend(h.chunks(e).map(<[f32]>::to_vec));
        }
        out
    }

    /// `-inf` for what a reduced vocabulary leaves out.
    fn logits(&self, row: &[f32]) -> Vec<f32> {
        let d = &self.draft;
        let head = d.output.as_ref().unwrap_or(&self.target.output_head);
        let logits = head.apply_batch(&rms_norm(row, &d.output_norm, d.shape.rms_eps), 1);
        let Some(d2t) = &d.d2t else {
            return logits;
        };
        let mut all = vec![f32::NEG_INFINITY; self.target.output_head.rows()];
        for (&token, logit) in d2t.iter().zip(logits) {
            all[token] = logit;
        }
        all
    }
}
