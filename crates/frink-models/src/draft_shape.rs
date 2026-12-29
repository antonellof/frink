//! What the draft heads that are files of their own have in common: the
//! hyperparameters every one of them reads ([`crate::dflash`],
//! [`crate::eagle3`]) and the KV they keep.

use frink_gguf::{GgmlType, GgufValue, TensorSource};

/// A draft whose layers frink does not run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShapeError {
    /// A metadata key the draft must carry.
    Missing(String),
    Unsupported(String),
}

/// The layers of a draft head, and what they read of the target.
#[derive(Debug, Clone, PartialEq)]
pub struct DraftShape {
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    /// Leading dimensions of each head that rotate.
    pub n_rot: usize,
    /// Target layers whose INPUT the draft reads.
    pub target_layers: Vec<usize>,
}

pub(crate) fn u64_array(file: &impl TensorSource, k: &str) -> Option<Vec<usize>> {
    match file.metadata(k)? {
        GgufValue::Array(items) => items
            .iter()
            .map(|v| v.as_u64().map(|x| x as usize))
            .collect(),
        _ => None,
    }
}

impl DraftShape {
    pub fn read(file: &impl TensorSource, arch: &str) -> Result<Self, ShapeError> {
        let key = |name: &str| format!("{arch}.{name}");
        let opt = |name: &str| file.metadata_u64(&key(name)).map(|v| v as usize);
        let req = |name: &str| opt(name).ok_or_else(|| ShapeError::Missing(key(name)));
        let unsupported = |what: String| Err(ShapeError::Unsupported(what));

        if let Some(kind) = file.metadata_str(&key("rope.scaling.type")) {
            if kind != "none" {
                return unsupported(format!("a draft with {kind} rope scaling"));
            }
        }
        let n_embd = req("embedding_length")?;
        let n_layer = req("block_count")?;
        let n_head = req("attention.head_count")?;
        let n_head_kv = opt("attention.head_count_kv").unwrap_or(n_head);
        let head_dim = opt("attention.key_length").unwrap_or(n_embd / n_head.max(1));
        let v_dim = opt("attention.value_length").unwrap_or(head_dim);
        if v_dim != head_dim || n_head == 0 || n_head_kv == 0 || n_head % n_head_kv != 0 {
            return unsupported(format!(
                "a draft with {n_head} query heads, {n_head_kv} KV heads, key width {head_dim} and \
                 value width {v_dim}"
            ));
        }
        let n_ff = req("feed_forward_length")?;
        let eps = key("attention.layer_norm_rms_epsilon");
        let rms_eps = file.metadata_f32(&eps).ok_or(ShapeError::Missing(eps))?;
        let n_rot = opt("rope.dimension_count").unwrap_or(head_dim);
        if n_rot > head_dim || !n_rot.is_multiple_of(2) {
            return unsupported(format!(
                "a draft rotating {n_rot} of {head_dim} head dimensions"
            ));
        }
        let layers = key("target_layers");
        let target_layers = u64_array(file, &layers)
            .filter(|layers| !layers.is_empty())
            .ok_or(ShapeError::Missing(layers))?;
        Ok(DraftShape {
            n_embd,
            n_layer,
            n_head,
            n_head_kv,
            head_dim,
            n_ff,
            rms_eps,
            rope_theta: file
                .metadata_f32(&key("rope.freq_base"))
                .unwrap_or(10_000.0),
            n_rot,
            target_layers,
        })
    }
}

/// A reduced vocabulary's tokens in the target's (`d2t`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TokenMap(Vec<usize>);

impl TokenMap {
    /// `d2t`, one 64-bit target token per token of the draft. `None` for a
    /// draft of the whole vocabulary.
    pub(crate) fn read(file: &impl TensorSource) -> Result<Option<Self>, ShapeError> {
        let Some(info) = file.find_tensor("d2t") else {
            return Ok(None);
        };
        let unsupported = |what: String| ShapeError::Unsupported(what);
        if info.dtype != GgmlType::I64 {
            let what = format!("one whose d2t is {:?} and not I64", info.dtype);
            return Err(unsupported(what));
        }
        let bytes = file
            .tensor_bytes("d2t")
            .map_err(|e| unsupported(format!("one whose d2t cannot be read ({e})")))?;
        let token = |b: &[u8; 8]| {
            let token = i64::from_le_bytes(*b);
            usize::try_from(token)
                .map_err(|_| unsupported(format!("one whose d2t names the token {token}")))
        };
        let tokens: Result<_, _> = bytes.as_chunks::<8>().0.iter().map(token).collect();
        Ok(Some(TokenMap(tokens?)))
    }

    /// Tokens the draft can name.
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether every token is one of a target of `vocab` tokens.
    pub(crate) fn within(&self, vocab: usize) -> bool {
        self.0.iter().all(|&token| token < vocab)
    }

    /// `values`, one per token of the draft, at the target's tokens, and
    /// `fill` at those the draft leaves out.
    pub(crate) fn scatter(&self, values: &[f32], vocab: usize, fill: f32) -> Vec<f32> {
        let mut all = vec![fill; vocab];
        for (&token, &value) in self.0.iter().zip(values) {
            all[token] = value;
        }
        all
    }
}

/// One layer's K and V rows, `n_head_kv * head_dim` values each, f32
/// whatever `-ctk` and `-ctv` say.
#[derive(Debug, Default, Clone)]
pub struct HeadKv {
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
}

impl HeadKv {
    /// Leaves the first `rows` of `width` values.
    pub(crate) fn truncate(&mut self, rows: usize, width: usize) {
        self.k.truncate(rows * width);
        self.v.truncate(rows * width);
    }
}
