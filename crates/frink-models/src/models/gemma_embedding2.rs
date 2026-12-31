//! `gemma-embedding2` (EmbeddingGemma 2): `src/models/gemma-embedding2.cpp`
//! at the pinned commit.
//!
//! Gemma 4's layers (`crate::gemma4_engine`) as an embedding model:
//!
//! - **The mask** (`:4-7`): as [`super::gemma_embedding`]'s, every token or,
//!   on a sliding layer, those within half the window on either side. The
//!   layout is a period of 6 unless the file says otherwise.
//! - **Per-layer inputs from the stream alone** (`:236-250`):
//!   `per_layer_model_proj` of the scaled token row, over `sqrt(n_embd)`,
//!   normed. There is no per-layer token table and so no `1 / sqrt(2)`.
//! - **Every layer has its own K and V**, the plain RoPE of its kind (no
//!   `rope_freqs`), and an output scale, all required (`:43-76`).
//! - **A projection after the last norm** (`:40-41`, `:228`) to
//!   `embedding_length_out`, the width of the answer, before the pooling.
//!
//! On Metal the products of the weight matrices run on the device and the
//! attention on the host.
//!
//! Evidence: `tests/gemma_embedding2_graphs.rs` against libllama's vectors,
//! `tests/gemma_embedding2_metal.rs` and `tests/encoder_plain_metal.rs`.

use frink_core::attention::FlashAttn;
use frink_core::cache::KvCache;
use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::ShardedGguf;
use rayon::prelude::*;

use crate::decoder::symmetric_keys;
use crate::decoder_encoder::{read_pooling, TextInput};
use crate::encoder::{EncodeError, TextEncoder};
use crate::gemma4_engine::{norm_rows, Gemma4Hparams, Gemma4LayerWeights};
use crate::gemma4_gguf_loader::{
    check_layer, equal_head_widths, fits, load_layer, read_layer_hparams,
};
use crate::loader::{assert_every_tensor_consumed, load_f32_vec, load_weight_matrix, LoadError};
use crate::pooling::PoolingType;

/// `general.architecture`.
pub const ARCH: &str = "gemma-embedding2";

/// Read upstream (`:11-13`) and not optional there; the shared reader has a
/// default for each but the window.
const REQUIRED_KEYS: [&str; 3] = [
    "attention.sliding_window",
    "attention.layer_norm_rms_epsilon",
    "embedding_length_per_layer_input",
];

pub struct GemmaEmbedding2 {
    hp: Gemma4Hparams,
    token_embd: WeightMatrix,
    per_layer_model_proj: WeightMatrix,
    per_layer_proj_norm: Vec<f32>,
    layers: Vec<Gemma4LayerWeights>,
    output_norm: Vec<f32>,
    output: WeightMatrix,
    pooling: PoolingType,
    input: TextInput,
}

fn refused(why: impl Into<String>) -> LoadError {
    LoadError::UnsupportedFeature(ARCH.into(), why.into())
}

impl GemmaEmbedding2 {
    pub(crate) fn load(file: &ShardedGguf) -> Result<Self, LoadError> {
        let key = |name: &str| format!("{ARCH}.{name}");
        if let Some(name) = REQUIRED_KEYS
            .iter()
            .find(|k| file.metadata(&key(k)).is_none())
        {
            return Err(LoadError::MissingHparam(key(name)));
        }
        let blocks =
            file.metadata_u64(&key("block_count"))
                .ok_or_else(|| LoadError::MissingHparam(key("block_count")))? as usize;
        let n_layer = crate::mtp_blocks::trunk_layers(file, ARCH, blocks)?.n_layers;
        let mut hp = read_layer_hparams(file, ARCH.into(), n_layer, blocks)?;
        // `attention.shared_kv_layers` is not read here.
        hp.n_layer_kv_from_start = n_layer;
        equal_head_widths(file, &hp, "gemma-embedding2.cpp:27-32")?;
        let n = hp.hidden_dim;
        let per_layer = hp.embd_per_layer;
        if per_layer == 0 {
            return Err(refused("embedding_length_per_layer_input is 0"));
        }

        let token_embd = load_weight_matrix(file, "token_embd.weight")?;
        fits(ARCH, "token_embd.weight", &token_embd, token_embd.rows(), n)?;
        let matrix = |name: &str, rows: usize| {
            let m = load_weight_matrix(file, name)?;
            fits(ARCH, name, &m, rows, n)?;
            Ok::<_, LoadError>(m)
        };
        let per_layer_model_proj = matrix("per_layer_model_proj.weight", per_layer * n_layer)?;
        // Required, and never the token table (`:41`).
        let n_out = file
            .metadata_u64(&key("embedding_length_out"))
            .filter(|&out| out > 0)
            .map_or(n, |out| out as usize);
        let output = matrix("output.weight", n_out)?;
        let layers = (0..n_layer)
            .map(|il| {
                let layer = load_layer(file, &hp, il)?;
                check_layer(&hp, il, &layer, true)?;
                Ok(layer)
            })
            .collect::<Result<_, LoadError>>()?;
        let encoder = Self {
            input: TextInput::read(file, ARCH, token_embd.rows())?,
            pooling: read_pooling(file, ARCH)?,
            per_layer_proj_norm: load_f32_vec(file, "per_layer_proj_norm.weight")?,
            output_norm: load_f32_vec(file, "output_norm.weight")?,
            token_embd,
            per_layer_model_proj,
            layers,
            output,
            hp,
        };
        assert_every_tensor_consumed(file)?;
        Ok(encoder)
    }

    /// Each layer's share of the per-layer input, for every row
    /// (`build_inp_per_layer`).
    fn per_layer_inputs(&self, hidden: &[f32]) -> Vec<Vec<f32>> {
        let hp = &self.hp;
        let scale = 1.0 / (hp.hidden_dim as f32).sqrt();
        let mut projected = self.per_layer_model_proj.apply_rows(hidden);
        projected.iter_mut().for_each(|x| *x *= scale);
        let normed = norm_rows(&projected, &self.per_layer_proj_norm, hp.rms_norm_eps);
        let width = hp.embd_per_layer;
        (0..hp.n_layer)
            .map(|il| {
                normed
                    .chunks_exact(width * hp.n_layer)
                    .flat_map(|row| &row[il * width..(il + 1) * width])
                    .copied()
                    .collect()
            })
            .collect()
    }

    /// Layer `il`'s attention over a whole text of `rows` rows.
    fn attend(&self, il: usize, rows: usize, q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
        let hp = &self.hp;
        let graph = FlashAttn::default().graph(false, KvDtype::F16.into(), rows);
        let width = hp.kv_heads(il) * hp.head_dim(il);
        // Flash attention casts K and V to f16.
        let mut cache = KvCache::new(hp.kv_heads(il), hp.head_dim(il)).with_dtype(KvDtype::F16);
        for (k, v) in k.chunks_exact(width).zip(v.chunks_exact(width)) {
            cache
                .push(k, v)
                .expect("unbounded KvCache growth is infallible");
        }
        let q_width = hp.n_heads * hp.head_dim(il);
        let mut out = vec![0f32; q.len()];
        out.par_chunks_mut(q_width)
            .zip(q.par_chunks(q_width))
            .enumerate()
            .for_each(|(row, (out, q))| {
                let keys = if hp.is_swa_layer(il) {
                    symmetric_keys(row, rows, hp.sliding_window)
                } else {
                    0..rows
                };
                let seen = keys.start * width..keys.end * width;
                let kv = (
                    cache.k_rows().slice(seen.clone()),
                    cache.v_rows().slice(seen),
                );
                out.copy_from_slice(&hp.attend(il, q, kv, None, graph));
            });
        out
    }
}

impl TextEncoder for GemmaEmbedding2 {
    fn n_embd(&self) -> usize {
        self.output.rows()
    }

    fn n_ctx_train(&self) -> usize {
        self.input.n_ctx_train()
    }

    fn pooling_type(&self) -> PoolingType {
        self.pooling
    }

    fn wrap_special(&self, pieces: &[u32]) -> Vec<u32> {
        self.input.wrap(pieces)
    }

    fn encode_on_worker(
        &self,
        tokens: &[u32],
        segments: Option<&[u32]>,
    ) -> Result<Vec<f32>, EncodeError> {
        let ids = self.input.check(tokens, segments)?;
        let hp = &self.hp;
        let scale = (hp.hidden_dim as f32).sqrt();
        let mut hidden: Vec<f32> = ids
            .iter()
            .flat_map(|&id| self.token_embd.dequant_row(id))
            .map(|x| x * scale)
            .collect();
        let inputs = self.per_layer_inputs(&hidden);
        for (il, (layer, input)) in self.layers.iter().zip(&inputs).enumerate() {
            let (attn_in, q) = layer.queries(hp, None, &hidden, il, 0);
            let (k, v) = layer.keys_values(hp, None, &attn_in, il, 0);
            let attn_out = self.attend(il, ids.len(), &q, &k, &v);
            hidden = layer.after_attention(hp, hidden, &attn_out);
            layer.add_per_layer(hp, &mut hidden, input);
            layer.scale_output(&mut hidden);
        }
        let normed = norm_rows(&hidden, &self.output_norm, hp.rms_norm_eps);
        Ok(self.output.apply_rows(&normed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frink_gguf::GgufValue;

    #[test]
    fn a_file_llama_cpp_does_not_load_is_refused_by_name() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/gemma_embedding2_mean_tiny.gguf"
        );
        let file = ShardedGguf::open(path).unwrap();
        for (hidden, key, value, why) in [
            (
                "blk.1.layer_output_scale.weight",
                "x",
                0,
                "blk.1.layer_output_scale",
            ),
            ("blk.1.attn_v.weight", "x", 0, "blk.1.attn_v"),
            ("output.weight", "x", 0, "output.weight"),
            ("", "embedding_length_out", 21, "output.weight is 20 by 32"),
            ("", "attention.value_length_swa", 16, "value_length_swa"),
            ("", "pooling_type", 4, "RANK"),
        ] {
            let name = |name: &str| {
                let kept = if name == hidden { "" } else { name };
                vec![kept.to_string()]
            };
            let keys = [(format!("{ARCH}.{key}"), GgufValue::U32(value))];
            let refused = GemmaEmbedding2::load(&file.view(name, &keys).unwrap());
            let refused = refused.err().expect(why).to_string();
            assert!(refused.contains(why), "{refused}");
        }
    }

    /// `load_swa_pattern`: a scalar is a period whose last layer is full.
    /// The file's own array says the same as a period of 2.
    #[test]
    fn a_scalar_pattern_is_a_period() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/gemma_embedding2_mean_tiny.gguf"
        );
        let file = ShardedGguf::open(path).unwrap();
        let rows = |file: &ShardedGguf| {
            let encoder = GemmaEmbedding2::load(file).unwrap();
            encoder.encode_tokens(&[2, 9, 13, 17, 21, 1]).unwrap()
        };
        let period = |n| {
            let key = format!("{ARCH}.attention.sliding_window_pattern");
            let keys = [(key, GgufValue::U32(n))];
            file.view(|name| vec![name.to_string()], &keys).unwrap()
        };
        assert_eq!(rows(&period(2)), rows(&file));
    }
}
