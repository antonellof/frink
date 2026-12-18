//! DENSE CROSS-LAYER CONNECTIONS (MUDD): a layer's attention input and
//! its residual each mixed, per token, from the inputs of earlier
//! layers.
//!
//! `src/models/limite.cpp` at the pin:
//!
//! ```text
//! hist[il] = inpL                                            // :123, every layer
//! if layer.mudd_up:                                          // :127
//!     w = mudd_up_b + mudd_up · gelu_erf(mudd_down · rms_norm(inpL))   // :130-132, {2*n_taps}
//!     cur   = Σ_j w[j]          * hist[taps[j]]              // :142-154 ("mudd_attn")
//!     resid = Σ_j w[n_taps + j] * hist[taps[j]]              // ("mudd_resid")
//! else:
//!     cur = resid = inpL
//! attn_in = rms_norm(cur)                                    // :159, no weight
//! ...
//! ffn_inp = resid * attn_resid_scale + attn_out              // :224
//! ```
//!
//! `taps` is row `il` of `{arch}.mudd.tap_indices`, `n_taps` wide
//! (`mudd.tap_count`); a layer whose first tap is negative has no
//! tensors and no mix (`:69`). The graph asserts every tap of a mixing
//! layer is in `[0, il]` (`:137`, a `GGML_ASSERT`: the process aborts),
//! so this refuses such a file at load. `hist[0]` is the normed
//! embedding (`:108`), the stream layer 0 reads.
//!
//! The sum is `ggml_dsv4_hc_pre` for four taps (`ops.cpp:11727-11788`,
//! one f32 `sum += x * w` loop per element, scale 1) and `ggml_mul` then
//! `ggml_sum_rows` for any other count (`:146-148`): [`mix_rows`] takes
//! each.
//!
//! # Where it lives
//!
//! [`crate::decoder::Decoder::attn_pre_norm`], the one attention
//! pre-norm of every host body: it records `hist[il]` for every layer and
//! replaces the stream and the norm's input on a mixing layer. A body
//! keeps a [`MuddHistory`] across its layer loop, which holds one copy of
//! the stream per layer for the step's rows. No fused stack carries a
//! history: `ModelConfig::mudd` keeps the model off every one of them,
//! and the fused view refuses a layer that holds [`MuddLayer`].

use frink_core::erf::gelu_erf;
use frink_core::WeightMatrix;
use frink_gguf::{GgufValue, TensorSource};

use crate::loader::{load_f32_vec, load_weight_matrix, LoadError};

/// `LLAMA_MAX_LAYERS`, the size of `hparams.mudd_tap_idx`
/// (`llama-hparams.h:260`), which bounds both the tap count and the
/// whole table (`limite.cpp:21-26`).
pub const MAX_TAP_TABLE: usize = 512;

/// `{arch}.mudd.*` as `limite.cpp:18-29` reads them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuddTaps {
    /// `mudd.tap_count`, positive.
    pub n_taps: usize,
    /// `mudd.feed_forward_length`: `mudd_down`'s output width.
    pub n_ff: usize,
    /// Per layer, the layers whose inputs it mixes, or `None` for a
    /// layer that mixes nothing (its first tap negative).
    pub layers: Vec<Option<Vec<usize>>>,
}

impl MuddTaps {
    /// Layer `l`'s taps, or `None` where it mixes nothing.
    pub fn taps(&self, l: usize) -> Option<&[usize]> {
        self.layers.get(l).and_then(|t| t.as_deref())
    }
}

/// The keys, where the graph reads them (`lines`): `Ok(None)` with no
/// tap count or a zero one, `Err` with the reason for a file llama.cpp
/// throws on at load (`:21-28`, `llama-model-loader.cpp:356-385`) or
/// aborts on at the first graph (`:137`).
pub fn read_taps(
    file: &dyn TensorSource,
    arch: &str,
    n_layers: usize,
    lines: &str,
) -> Result<Option<MuddTaps>, String> {
    let key = |s: &str| format!("{arch}.mudd.{s}");
    let n_taps = match file.metadata(&key("tap_count")) {
        None => return Ok(None),
        Some(GgufValue::U32(0)) => return Ok(None),
        Some(GgufValue::U32(n)) => *n as usize,
        Some(other) => {
            return Err(format!(
                "`{}` is {other:?}; {lines} reads a uint32",
                key("tap_count")
            ))
        }
    };
    if n_taps > MAX_TAP_TABLE || n_layers.saturating_mul(n_taps) > MAX_TAP_TABLE {
        return Err(format!(
            "{n_layers} layers of {n_taps} MUDD taps exceed the {MAX_TAP_TABLE}-entry tap \
             table; {lines} throws"
        ));
    }
    let n_ff = match file.metadata(&key("feed_forward_length")) {
        Some(GgufValue::U32(n)) => *n as usize,
        Some(other) => {
            return Err(format!(
                "`{}` is {other:?}; {lines} reads a uint32",
                key("feed_forward_length")
            ))
        }
        None => {
            return Err(format!(
                "`{}` is absent; {lines} reads it REQUIRED when the tap count is positive",
                key("feed_forward_length")
            ))
        }
    };
    let name = key("tap_indices");
    let Some(GgufValue::Array(items)) = file.metadata(&name) else {
        return Err(format!(
            "`{name}` is absent or not an array; {lines} reads it REQUIRED when the tap \
             count is positive"
        ));
    };
    if items.len() > MAX_TAP_TABLE {
        return Err(format!(
            "`{name}` has {} entries; llama-model-loader.cpp:384-386 throws past {MAX_TAP_TABLE}",
            items.len()
        ));
    }
    // `hparams.mudd_tap_idx` is prefilled with -1 (`:17`) and the array
    // copied over its head; uint32 entries are reinterpreted, bools are
    // 0 or 1 (`llama-model-loader.cpp:366-398`).
    let mut table = vec![-1i32; n_layers * n_taps];
    for (slot, item) in table.iter_mut().zip(items) {
        *slot = match item {
            GgufValue::I32(v) => *v,
            GgufValue::U32(v) => *v as i32,
            GgufValue::Bool(b) => i32::from(*b),
            other => {
                return Err(format!(
                    "`{name}` holds {other:?}; llama-model-loader.cpp:366-376 reads an \
                     int32, uint32 or bool array"
                ))
            }
        };
    }
    let mut layers = Vec::with_capacity(n_layers);
    for (il, row) in table.chunks(n_taps).enumerate() {
        if row[0] < 0 {
            layers.push(None);
            continue;
        }
        let mut taps = Vec::with_capacity(n_taps);
        for &t in row {
            if t < 0 || t as usize > il {
                return Err(format!(
                    "layer {il} taps layer {t}; limite.cpp:137 asserts every tap of a mixing \
                     layer is in [0, {il}] and aborts"
                ));
            }
            taps.push(t as usize);
        }
        layers.push(Some(taps));
    }
    Ok(Some(MuddTaps {
        n_taps,
        n_ff,
        layers,
    }))
}

/// One mixing layer's weights (`limite.cpp:69-74`), all REQUIRED there.
pub struct MuddLayer {
    /// `mudd_down`, `{n_embd, n_mudd}`.
    pub down: WeightMatrix,
    /// `mudd_up`, `{n_mudd, 2 * n_taps}`: rows `[0, n_taps)` weigh the
    /// attention input, `[n_taps, 2 * n_taps)` the residual.
    pub up: WeightMatrix,
    /// `mudd_up.bias`, `{2 * n_taps}`.
    pub up_bias: Vec<f32>,
}

impl MuddLayer {
    /// Layer `l`'s weights where `config.mudd` taps it, sized by the keys
    /// and refused by name when absent or mis-shaped; `None` elsewhere,
    /// so a file carrying them on an untapped layer is refused as unread
    /// (as llama.cpp's tensor count refuses it).
    pub fn load(
        file: &impl TensorSource,
        arch: &str,
        config: &crate::ModelConfig,
        l: usize,
    ) -> Result<Option<Self>, LoadError> {
        let Some(mudd) = &config.mudd else {
            return Ok(None);
        };
        if mudd.taps(l).is_none() {
            return Ok(None);
        }
        let refuse = |why: String| LoadError::UnsupportedFeature(arch.to_string(), why);
        let required = |name: String| -> Result<String, LoadError> {
            if file.find_tensor(&name).is_none() {
                return Err(refuse(format!(
                    "`{name}` is absent; limite.cpp:71-73 creates it REQUIRED on a layer whose \
                     first tap is not negative"
                )));
            }
            Ok(name)
        };
        let down = load_weight_matrix(file, &required(format!("blk.{l}.mudd_down.weight"))?)?;
        let up = load_weight_matrix(file, &required(format!("blk.{l}.mudd_up.weight"))?)?;
        let up_bias = load_f32_vec(file, &required(format!("blk.{l}.mudd_up.bias"))?)?;
        let width = 2 * mudd.n_taps;
        let shapes = [
            (
                "mudd_down",
                (down.rows(), down.cols()),
                (mudd.n_ff, config.hidden_dim),
            ),
            ("mudd_up", (up.rows(), up.cols()), (width, mudd.n_ff)),
            ("mudd_up.bias", (up_bias.len(), 1), (width, 1)),
        ];
        for (name, got, want) in shapes {
            if got != want {
                return Err(refuse(format!(
                    "`blk.{l}.{name}` is {got:?} (rows, cols); limite.cpp:71-73 creates it \
                     {want:?}"
                )));
            }
        }
        Ok(Some(Self { down, up, up_bias }))
    }

    /// The `2 * n_taps` mixing weights of each of `rows` rows of the
    /// layer's input `x` (`:130-132`): RMS-normed with no weight, down,
    /// `gelu_erf`, up, plus the bias.
    pub fn weights(&self, x: &[f32], rows: usize, eps: f32) -> Vec<f32> {
        let width = x.len() / rows;
        let normed: Vec<f32> = x
            .chunks(width)
            .flat_map(|row| crate::norm::rms_norm_no_params(row, eps))
            .collect();
        let mut down = if rows == 1 {
            self.down.apply(&normed)
        } else {
            self.down.apply_batch(&normed, rows)
        };
        for v in down.iter_mut() {
            *v = gelu_erf(*v);
        }
        let mut w = if rows == 1 {
            self.up.apply(&down)
        } else {
            self.up.apply_batch(&down, rows)
        };
        for row in w.chunks_mut(self.up_bias.len()) {
            for (v, b) in row.iter_mut().zip(&self.up_bias) {
                *v += b;
            }
        }
        w
    }
}

/// Every layer's input so far, for the step's rows: `hist[il]` of
/// `limite.cpp:117-123`, one entry per layer the body has reached.
#[derive(Debug, Default)]
pub struct MuddHistory(Vec<Vec<f32>>);

/// One mix of the step's rows (`:142-152`): row `r` of the result is
/// `Σ_j w[r][offset + j] * hist[taps[j]][r]`, element by element, in
/// the arithmetic of the op the graph picks for `taps.len()`.
///
/// `w` is `[rows][2 * n_taps]` ([`MuddLayer::weights`]); `offset` is 0
/// for the attention input and `n_taps` for the residual.
pub fn mix_rows(
    hist: &[Vec<f32>],
    taps: &[usize],
    w: &[f32],
    offset: usize,
    rows: usize,
) -> Vec<f32> {
    let n_taps = taps.len();
    let width = hist[taps[0]].len() / rows;
    let mut out = vec![0f32; rows * width];
    let mut x = vec![0f32; n_taps];
    let mut prods = vec![0f32; n_taps];
    for (r, out_row) in out.chunks_mut(width).enumerate() {
        let wr = &w[r * 2 * n_taps + offset..][..n_taps];
        for (i, o) in out_row.iter_mut().enumerate() {
            for (xj, &t) in x.iter_mut().zip(taps) {
                *xj = hist[t][r * width + i];
            }
            *o = if n_taps == 4 {
                // `ggml_dsv4_hc_pre`: `float sum = 0; sum += xv * wv;`,
                // a scalar C loop over the taps, then `scale * sum` with
                // `scale` 1.
                frink_core::ggml_f32::scalar_loop_dot(&x, wr)
            } else {
                // `ggml_mul` (each product rounded), then `ggml_sum_rows`
                // over the taps (`ggml_vec_sum_f32`).
                for ((p, a), b) in prods.iter_mut().zip(&x).zip(wr) {
                    *p = a * b;
                }
                frink_core::ggml_f32::vec_sum(&prods)
            };
        }
    }
    out
}

impl crate::decoder::Decoder {
    /// A body's history for one step, or `None` for a model without
    /// MUDD (which then records nothing).
    pub(crate) fn mudd_history(&self) -> Option<MuddHistory> {
        self.config.mudd.as_ref().map(|_| MuddHistory::default())
    }

    /// The ATTENTION pre-norm of layer `l`, the one every host body
    /// takes: records the layer's input in `hist`, and on a mixing layer
    /// replaces the stream with the residual mix and norms the attention
    /// mix in its place. Everything else is
    /// [`Self::pre_norm_residual`].
    pub(crate) fn attn_pre_norm(
        &self,
        l: usize,
        layer: &crate::decoder::LayerWeights,
        hidden: &mut [f32],
        rows: usize,
        hist: &mut Option<MuddHistory>,
    ) -> Vec<f32> {
        let Some(MuddHistory(seen)) = hist else {
            return self.pre_norm_residual(&layer.attn.norm_weight, hidden, rows);
        };
        assert_eq!(seen.len(), l, "the MUDD history skipped a layer");
        seen.push(hidden.to_vec());
        let taps = self.config.mudd.as_ref().and_then(|m| m.taps(l));
        let (Some(taps), Some(weights)) = (taps, &layer.attn.mudd) else {
            debug_assert!(taps.is_none() && layer.attn.mudd.is_none());
            return self.pre_norm_residual(&layer.attn.norm_weight, hidden, rows);
        };
        let w = weights.weights(hidden, rows, self.config.rms_norm_eps);
        let mut attn_in = mix_rows(seen, taps, &w, 0, rows);
        hidden.copy_from_slice(&mix_rows(seen, taps, &w, taps.len(), rows));
        self.pre_norm_residual(&layer.attn.norm_weight, &mut attn_in, rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;

    fn ints(xs: &[i32]) -> GgufValue {
        GgufValue::Array(xs.iter().map(|&x| GgufValue::I32(x)).collect())
    }

    fn file(n_taps: u32, idx: GgufValue) -> StubSource {
        StubSource::with_tensors(&[])
            .with_key("limite.mudd.tap_count", GgufValue::U32(n_taps))
            .with_key("limite.mudd.feed_forward_length", GgufValue::U32(8))
            .with_key("limite.mudd.tap_indices", idx)
    }

    /// The table as `limite.cpp:18-29,69,137` reads it: a row whose first
    /// tap is negative mixes nothing, a short array leaves -1, and a tap
    /// past its own layer (or a negative one after the first) is the
    /// abort refused at load. A count past the table throws.
    #[test]
    fn the_tap_table_is_read_as_limite_reads_it() {
        let got = read_taps(&file(2, ints(&[-1, 5, 0, 0, 1, 0])), "limite", 4, "l")
            .unwrap()
            .unwrap();
        assert_eq!(
            got.layers,
            vec![None, Some(vec![0, 0]), Some(vec![1, 0]), None],
            "the short array leaves layer 3 at -1"
        );
        assert_eq!((got.n_taps, got.n_ff), (2, 8));
        let empty = StubSource::with_tensors(&[]);
        assert_eq!(read_taps(&empty, "limite", 4, "l"), Ok(None));
        assert_eq!(read_taps(&file(0, ints(&[])), "limite", 4, "l"), Ok(None));
        let past = read_taps(&file(2, ints(&[-1, 0, 0, 2])), "limite", 2, "l").unwrap_err();
        assert!(past.contains("layer 1 taps layer 2"), "{past}");
        let neg = read_taps(&file(2, ints(&[0, -1])), "limite", 1, "l").unwrap_err();
        assert!(neg.contains("layer 0 taps layer -1"), "{neg}");
        let big = read_taps(&file(2, ints(&[])), "limite", 257, "l").unwrap_err();
        assert!(big.contains("exceed the 512-entry"), "{big}");
        let missing = StubSource::with_tensors(&[])
            .with_key("limite.mudd.tap_count", GgufValue::U32(1))
            .with_key("limite.mudd.feed_forward_length", GgufValue::U32(8));
        assert!(read_taps(&missing, "limite", 2, "l")
            .unwrap_err()
            .contains("tap_indices` is absent"));
    }

    /// Both ops against the formula, on taps that repeat and skip, with
    /// the attention and residual halves of `w` told apart: a mix that
    /// read one half for both, or indexed `hist` by `j` instead of
    /// `taps[j]`, answers otherwise.
    #[test]
    fn a_mix_weighs_each_tapped_layer_input_by_its_own_weight() {
        let hist = vec![vec![1.0f32, 2.0], vec![10.0, 20.0], vec![100.0, 200.0]];
        for taps in [vec![2usize, 0, 0, 1], vec![2, 0, 1]] {
            let n = taps.len();
            let w: Vec<f32> = (0..2 * n).map(|i| 0.5 + i as f32).collect();
            for offset in [0, n] {
                let got = mix_rows(&hist, &taps, &w, offset, 1);
                for (i, g) in got.iter().enumerate() {
                    let want: f32 = (0..n).map(|j| w[offset + j] * hist[taps[j]][i]).sum();
                    assert!((g - want).abs() < 1e-4, "{taps:?} {offset}: {g} vs {want}");
                }
            }
        }
    }
}
