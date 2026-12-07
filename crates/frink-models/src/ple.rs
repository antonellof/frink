//! The PLE (Per-Layer Embeddings) n-gram hash for qwen4exp.
//!
//! `qwen4exp.cpp:1294-1497` (`llm_graph_input_qwen4exp_ple`), per token:
//!
//! ```text
//! ctx[0] = current token (or image token if it's an embd batch)
//! ctx[s] = predecessor s positions back, or EOS if cut
//!
//! for n = 2..=n_gram:
//!   mixed = (ctx[0] * m[0]) ^ (ctx[1] * m[1]) ^ ... ^ (ctx[n-1] * m[n-1])
//!   base = (n - 2) * per_gram
//!   for g = 0..per_gram:
//!     h_i = base + g
//!     idx[i * n_heads + h_i] = mixed % head_vocab_sizes[h_i] + head_offsets[h_i]
//! ```
//!
//! The hash runs host-side because ggml has no int64 and no xor. EOS resets
//! the window: an EOS in the window cuts everything at or before it.
//!
//! # Predecessors
//!
//! Predecessors come from the KV cells (`ext.tok`); `apply_ubatch()` already
//! stored this ubatch, so its own tokens count too. A missing predecessor
//! (before the sequence start, or no cached cell) reads as EOS.
//!
//! # Which layers
//!
//! `qwen4exp.cpp:17-24`: `{arch}.attention.recurrent_layers` (a bool per
//! layer over `n_layer_all`, the MTP block included) when the file
//! carries it, else `(i + 1) % full_attention_interval != 0` with the
//! interval from `{arch}.full_attention_interval` (default 4).
//!
//! # Evidence
//!
//! TODO: fixtures against libllama.

/// The PLE n-gram hash parameters for one model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleHparams {
    /// `ple.ngram_size`: the size of the n-gram window.
    pub n_gram: usize,
    /// `ple.heads_per_ngram`: how many heads per n-gram size.
    pub heads_per_ngram: usize,
    /// `ple.layer_multipliers`: one multiplier per n-gram size.
    pub layer_multipliers: Vec<u64>,
    /// `ple.head_offsets`: one offset per head.
    pub head_offsets: Vec<u64>,
    /// `ple.head_vocab_sizes`: one vocab size per head.
    pub head_vocab_sizes: Vec<u64>,
    /// `ple.eos_token_id`: the EOS token that resets the window.
    pub eos_token_id: i64,
    /// `ple.image_token_id`: the image token (or 0 if not set).
    pub image_token_id: i64,
}

impl PleHparams {
    /// The total number of heads: `sum(heads_per_ngram)` for `n = 2..=n_gram`.
    pub fn n_heads(&self) -> usize {
        self.heads_per_ngram * (self.n_gram - 1)
    }

    /// Read the PLE hparams from a file.
    pub fn read(
        file: &impl frink_gguf::TensorSource,
        arch: &str,
    ) -> Result<Self, crate::loader::LoadError> {
        #[allow(unused_imports)]
        use frink_gguf::TensorSource;

        let read = |k: &str| {
            file.metadata_u64(&format!("{arch}.ple.{k}"))
                .map(|v| v as usize)
                .ok_or_else(|| crate::loader::LoadError::MissingHparam(format!("{arch}.ple.{k}")))
        };

        let n_gram = read("ngram_size")?;
        let heads_per_ngram = read("heads_per_ngram")?;

        // Read the arrays
        let layer_multipliers =
            read_u64_array(file, &format!("{arch}.ple.layer_multipliers"), n_gram)?;
        let head_offsets = read_u64_array(
            file,
            &format!("{arch}.ple.head_offsets"),
            heads_per_ngram * (n_gram - 1),
        )?;
        let head_vocab_sizes = read_u64_array(
            file,
            &format!("{arch}.ple.head_vocab_sizes"),
            heads_per_ngram * (n_gram - 1),
        )?;

        let eos_token_id = file
            .metadata_u64(&format!("{arch}.ple.eos_token_id"))
            .ok_or_else(|| {
                crate::loader::LoadError::MissingHparam(format!("{arch}.ple.eos_token_id"))
            })? as i64;
        let image_token_id = file
            .metadata_u64(&format!("{arch}.ple.image_token_id"))
            .unwrap_or(0) as i64;

        Ok(Self {
            n_gram,
            heads_per_ngram,
            layer_multipliers,
            head_offsets,
            head_vocab_sizes,
            eos_token_id,
            image_token_id,
        })
    }
}

/// Read a u64 array from the file metadata.
fn read_u64_array(
    _file: &impl frink_gguf::TensorSource,
    key: &str,
    _expected_len: usize,
) -> Result<Vec<u64>, crate::loader::LoadError> {
    // TODO: implement array reading from GGUF metadata
    // For now, return an error
    Err(crate::loader::LoadError::UnsupportedFeature(
        "ple".to_string(),
        format!("array metadata key {key} not yet supported"),
    ))
}

/// The PLE n-gram hash row indices for one ubatch.
///
/// Each position in the ubatch gets `n_heads` row indices into the
/// per-layer token embedding table.
#[derive(Debug, Clone)]
pub struct PleRows {
    /// The row indices, `n_heads * n_tokens` in size.
    pub idx: Vec<i32>,
}

impl PleRows {
    /// Compute the PLE row indices for one ubatch.
    ///
    /// # Arguments
    ///
    /// * `hparams` - The PLE hyperparameters.
    /// * `tokens` - The token IDs for the current ubatch.
    /// * `prev` - The predecessor tokens (oldest-first), one per position.
    /// * `n_tokens` - The number of tokens in the ubatch.
    pub fn new(hparams: &PleHparams, tokens: &[i64], prev: &[i64], n_tokens: usize) -> Self {
        let n_gram = hparams.n_gram;
        let n_heads = hparams.n_heads();
        let per_gram = hparams.heads_per_ngram;
        let eos = hparams.eos_token_id;
        let n_prev = n_gram - 1;

        let mut idx = vec![0; n_heads * n_tokens];

        for i in 0..n_tokens {
            // Build the context window: [current, prev[n-2], prev[n-3], ..., prev[0]]
            let mut ctx = vec![0; n_gram];
            ctx[0] = tokens[i];

            let mut cut = false;
            for s in 1..n_gram {
                // predecessor s positions back; prev[] is oldest-first
                let t = if cut {
                    -1 // LLAMA_TOKEN_NULL
                } else {
                    prev[i * n_prev + (n_prev - s)]
                };

                cut = cut || t < 0 || t == eos;
                ctx[s] = if cut { eos } else { t };
            }

            // Compute the hash for each n-gram size
            for n in 2..=n_gram {
                let mut mixed = (ctx[0] as u64) * hparams.layer_multipliers[0];
                for j in 1..n {
                    mixed ^= (ctx[j] as u64) * hparams.layer_multipliers[j];
                }

                let base = (n - 2) * per_gram;
                for g in 0..per_gram {
                    let h_i = base + g;
                    idx[i * n_heads + h_i] =
                        (mixed % hparams.head_vocab_sizes[h_i] + hparams.head_offsets[h_i]) as i32;
                }
            }
        }

        Self { idx }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ple_hparams_n_heads() {
        let hparams = PleHparams {
            n_gram: 4,
            heads_per_ngram: 2,
            layer_multipliers: vec![1, 2, 3],
            head_offsets: vec![0, 100, 200, 300],
            head_vocab_sizes: vec![1000, 2000, 3000, 4000],
            eos_token_id: 1,
            image_token_id: 0,
        };

        assert_eq!(hparams.n_heads(), 2 * (4 - 1)); // heads_per_ngram * (n_gram - 1)
    }

    #[test]
    fn ple_rows_new() {
        let hparams = PleHparams {
            n_gram: 2,
            heads_per_ngram: 1,
            layer_multipliers: vec![7, 11], // m[0] and m[1]
            head_offsets: vec![0, 100],
            head_vocab_sizes: vec![100, 200],
            eos_token_id: 1,
            image_token_id: 0,
        };

        let tokens = vec![42];
        let prev = vec![1]; // EOS

        let rows = PleRows::new(&hparams, &tokens, &prev, 1);

        // With n_gram=2, we compute one n-gram:
        // ctx[0] = 42, ctx[1] = 1 (EOS, because prev[0] = 1 and cut=true)
        // mixed = 42 * 7 = 294, then mixed ^= 1 * 11 = 294 ^ 11 = 301
        // row = 301 % 100 + 0 = 1
        assert_eq!(rows.idx.len(), 1);
        assert_eq!(rows.idx[0], 1);
    }

    #[test]
    fn ple_rows_eos_cuts_context() {
        let hparams = PleHparams {
            n_gram: 3,
            heads_per_ngram: 1,
            layer_multipliers: vec![1, 2, 3],
            head_offsets: vec![0, 1000, 2000],
            head_vocab_sizes: vec![100, 200, 300],
            eos_token_id: 1,
            image_token_id: 0,
        };

        let tokens = vec![42];
        let prev = vec![1, 1]; // Two EOS tokens

        let rows = PleRows::new(&hparams, &tokens, &prev, 1);

        // With n_gram=3 and prev=[EOS, EOS], the context is cut:
        // ctx[0] = 42, ctx[1] = 1 (EOS), ctx[2] = 1 (EOS)
        // For n=2: mixed = 42 * 1 = 42, then mixed ^= 1 * 2 = 42 ^ 2 = 40
        //   base = 0, h_i = 0, row = 40 % 100 + 0 = 40
        // For n=3: mixed = 42 * 1 = 42, then mixed ^= 1 * 2 = 40, then mixed ^= 1 * 3 = 43
        //   base = 1, h_i = 1, row = 43 % 200 + 1000 = 1043
        assert_eq!(rows.idx.len(), 2);
        assert_eq!(rows.idx[0], 40);
        assert_eq!(rows.idx[1], 1043);
    }
}
