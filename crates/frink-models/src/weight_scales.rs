//! `<tensor>.scale` and `<tensor>.input_scale`: the factors a file may
//! hold beside a weight that a graph multiplies by.
//!
//! llama.cpp looks for the pair beside every `.weight` its architecture
//! table gives a matrix product (`llama_model_base::create_tensor`), and
//! `build_lora_mm` multiplies the finished product by the first. A plain
//! product takes one value, a routed one a value or one an expert. The
//! `.input_scale` is a hint for a backend that quantizes the activations
//! to `NVFP4` itself; ggml's CPU and Metal backends do not read it, so it
//! is checked and has no effect here either.
//!
//! Three converters write them: `conversion/base.py` beside every `NVFP4`
//! weight, whose blocks mean nothing without theirs; `talkie`'s two
//! projection gains; and BitNet's before it folded them into the weights.
//!
//! [`WeightScales::read`] runs where a matrix is built from a file, and
//! the matrix keeps the factor (`frink_core::WeightMatrix::Scaled`), so no
//! graph has a scale to apply. What is refused, by name:
//!
//! - an `NVFP4` weight without its `.scale`, and one whose rows are looked
//!   up (`token_embd`), which llama.cpp refuses as well;
//! - a value an output channel, which llama.cpp takes. Its converter
//!   writes them for FP8 weights, a type frink has no kernel for;
//! - a companion no matrix took ([`refuse_unread`]), whatever
//!   `FRINK_ALLOW_UNKNOWN_TENSORS` says: the weight beside it would run at
//!   the wrong magnitude.

use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::{GgmlType, TensorSource};

use crate::LoadError;

/// The factors of one weight tensor.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum WeightScales {
    None,
    /// The whole tensor's.
    One(f32),
    /// Of each expert of a routed tensor.
    PerExpert(Vec<f32>),
}

/// The tensors `llm_tensor_info_for` gives `GGML_OP_GET_ROWS`, by the
/// last part of their name: no product, so no scale.
const ROW_LOOKUPS: [&str; 15] = [
    "token_embd",
    "position_embd",
    "token_types",
    "value_embd",
    "per_layer_token_embd",
    "embed_tokens",
    "attn_rel_b",
    "attn_compressor_ape",
    "indexer_compressor_ape",
    "ffn_gate_tid2eid",
    "ffn_exp_embd",
    "markov_w1",
    "mask_embd",
    "selector_predecessor",
    "selector_successor",
];

fn is_row_lookup(stem: &str) -> bool {
    stem.rsplit('.')
        .next()
        .is_some_and(|n| ROW_LOOKUPS.contains(&n))
}

/// Whether `stem` (`blk.3.ffn_up_exps`) is a `GGML_OP_MUL_MAT_ID` weight.
fn is_routed(stem: &str) -> bool {
    stem.ends_with("_exps") || stem.ends_with("_chexps")
}

/// A companion as the file has it.
struct Companion<'a> {
    name: String,
    dtype: GgmlType,
    bytes: &'a [u8],
}

impl Companion<'_> {
    fn find<'f>(
        file: &'f impl TensorSource,
        stem: &str,
        suffix: &str,
    ) -> Result<Option<Companion<'f>>, LoadError> {
        let name = format!("{stem}.{suffix}");
        let Some(info) = file.find_tensor(&name) else {
            return Ok(None);
        };
        Ok(Some(Companion {
            dtype: info.dtype,
            bytes: file.tensor_bytes(&name)?,
            name,
        }))
    }

    fn values(&self) -> Result<Vec<f32>, LoadError> {
        if self.dtype != GgmlType::F32 {
            return Err(refused(&self.name, "a weight scale must be F32"));
        }
        let values = self.bytes.as_chunks::<4>().0;
        Ok(values.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }
}

fn refused(name: &str, why: &str) -> LoadError {
    LoadError::UnsupportedFeature(name.to_string(), format!("{name}: {why}"))
}

impl WeightScales {
    /// The factors of `<stem>.weight`, `parts` matrices of type `dtype`.
    pub(crate) fn read(
        file: &impl TensorSource,
        weight: &str,
        dtype: GgmlType,
        parts: usize,
    ) -> Result<Self, LoadError> {
        let Some(stem) = weight.strip_suffix(".weight") else {
            return Self::decide(weight, dtype, parts, None, None);
        };
        let find = |suffix| Companion::find(file, stem, suffix);
        if is_row_lookup(stem) {
            return Self::of_rows(weight, dtype);
        }
        Self::decide(weight, dtype, parts, find("scale")?, find("input_scale")?)
    }

    /// For a tensor whose rows are looked up. A companion beside one stays
    /// unread, and is refused as such.
    fn of_rows(weight: &str, dtype: GgmlType) -> Result<Self, LoadError> {
        match dtype {
            GgmlType::NVFP4 => Err(refused(
                weight,
                "an NVFP4 tensor whose rows are looked up has nowhere to take its scale",
            )),
            _ => Ok(Self::None),
        }
    }

    fn decide(
        weight: &str,
        dtype: GgmlType,
        parts: usize,
        scale: Option<Companion<'_>>,
        input_scale: Option<Companion<'_>>,
    ) -> Result<Self, LoadError> {
        let routed = weight.strip_suffix(".weight").is_some_and(is_routed);
        if let Some(s) = input_scale {
            let n = s.values()?.len();
            if n != 1 && !(routed && n == parts) {
                return Err(refused(
                    &s.name,
                    "an input scale is one value, or one an expert",
                ));
            }
        }
        let Some(scale) = scale else {
            return match dtype {
                GgmlType::NVFP4 => Err(refused(weight, "an NVFP4 weight needs its `.scale`")),
                _ => Ok(Self::None),
            };
        };
        match scale.values()? {
            v if v.len() == 1 => Ok(Self::One(v[0])),
            v if routed && v.len() == parts => Ok(Self::PerExpert(v)),
            v => Err(refused(
                &scale.name,
                &format!(
                    "{} values; frink multiplies a product by one value, or a routed one by one \
                     an expert, and has no product scaled by output channel",
                    v.len()
                ),
            )),
        }
    }

    /// What part `e` is multiplied by; `None` for a factor of one.
    pub(crate) fn of(&self, e: usize) -> Option<f32> {
        let scale = match self {
            Self::None => return None,
            Self::One(s) => *s,
            Self::PerExpert(s) => s[e],
        };
        (scale != 1.0).then_some(scale)
    }

    /// `m`, part `e` of the tensor, with its factor.
    pub(crate) fn on(&self, e: usize, m: WeightMatrix) -> WeightMatrix {
        match self.of(e) {
            Some(scale) => m.scaled(scale),
            None => m,
        }
    }
}

/// Refuses the scale companions among `unread`, the tensors no loader
/// asked for.
pub(crate) fn refuse_unread(unread: &[String]) -> Result<(), LoadError> {
    let scales = |n: &&String| n.ends_with(".scale") || n.ends_with(".input_scale");
    let Some(name) = unread.iter().find(scales) else {
        return Ok(());
    };
    Err(refused(
        name,
        &format!(
            "per-tensor weight scales ({} in this file) that no product here applies; the \
             weights beside them would run at the wrong magnitude",
            unread.iter().filter(scales).count()
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decide(
        weight: &str,
        dtype: GgmlType,
        scale: Option<&[f32]>,
        input: Option<&[f32]>,
    ) -> Result<WeightScales, String> {
        let bytes = |v: &[f32]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let (scale, input) = (scale.map(bytes), input.map(bytes));
        let companion = |bytes: &'static str, b: &Option<Vec<u8>>| {
            b.as_ref().map(|b| (format!("w.{bytes}"), b.clone()))
        };
        let (s, i) = (companion("scale", &scale), companion("input_scale", &input));
        fn view(c: &Option<(String, Vec<u8>)>) -> Option<Companion<'_>> {
            c.as_ref().map(|(name, bytes)| Companion {
                name: name.clone(),
                dtype: GgmlType::F32,
                bytes,
            })
        }
        WeightScales::decide(weight, dtype, 3, view(&s), view(&i)).map_err(|e| e.to_string())
    }

    const PLAIN: &str = "blk.0.attn_q.weight";
    const ROUTED: &str = "blk.0.ffn_up_exps.weight";

    #[test]
    fn a_scale_is_one_value_or_one_an_expert() {
        let q8 = GgmlType::Q8_0;
        assert_eq!(decide(PLAIN, q8, None, None), Ok(WeightScales::None));
        assert_eq!(
            decide(PLAIN, q8, Some(&[2.0]), None),
            Ok(WeightScales::One(2.0))
        );
        let each = decide(ROUTED, q8, Some(&[2.0, 1.0, 0.5]), None).unwrap();
        assert_eq!([0, 1, 2].map(|e| each.of(e)), [Some(2.0), None, Some(0.5)]);
        let one = decide(ROUTED, q8, Some(&[2.0]), None).unwrap();
        assert_eq!([0, 1, 2].map(|e| one.of(e)), [Some(2.0); 3]);
        // Three heads are not three experts.
        for (name, scale) in [(PLAIN, &[1.0; 3][..]), (ROUTED, &[1.0; 4])] {
            let e = decide(name, q8, Some(scale), None).unwrap_err();
            assert!(e.contains("w.scale") && e.contains("output channel"), "{e}");
        }
    }

    #[test]
    fn an_input_scale_is_checked_and_changes_nothing() {
        for (name, input, ok) in [
            (PLAIN, &[0.5][..], true),
            (PLAIN, &[0.5; 3], false),
            (ROUTED, &[0.5; 3], true),
            (ROUTED, &[0.5; 4], false),
        ] {
            let got = decide(name, GgmlType::NVFP4, Some(&[2.0]), Some(input));
            assert_eq!(got.is_ok(), ok, "{name} {input:?}");
            if ok {
                assert_eq!(got, Ok(WeightScales::One(2.0)));
            }
        }
    }

    #[test]
    fn an_nvfp4_weight_without_its_scale_is_refused() {
        let e = decide(PLAIN, GgmlType::NVFP4, None, None).unwrap_err();
        assert!(e.contains(PLAIN) && e.contains(".scale"), "{e}");
    }

    #[test]
    fn a_looked_up_table_takes_no_scale_and_so_cannot_be_nvfp4() {
        assert!(is_row_lookup("token_embd") && is_row_lookup("blk.9.nextn.embed_tokens"));
        assert!(!is_row_lookup("output") && !is_row_lookup("blk.0.attn_q"));
        let of = |dtype| WeightScales::of_rows("token_embd.weight", dtype);
        assert_eq!(of(GgmlType::Q8_0).unwrap(), WeightScales::None);
        let e = of(GgmlType::NVFP4).unwrap_err().to_string();
        assert!(
            e.contains("token_embd.weight") && e.contains("looked up"),
            "{e}"
        );
    }

    #[test]
    fn a_scale_of_another_type_is_refused() {
        let half = Companion {
            name: "w.scale".into(),
            dtype: GgmlType::F16,
            bytes: &[0, 60],
        };
        let e = WeightScales::decide(PLAIN, GgmlType::Q8_0, 1, Some(half), None).unwrap_err();
        assert!(e.to_string().contains("must be F32"), "{e}");
    }

    /// Only the two suffixes are companions, not a name with "scale" in it.
    #[test]
    fn an_unread_companion_is_refused_by_name() {
        let names = |n: &[&str]| n.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        for name in ["output.scale", "blk.0.attn_q.input_scale"] {
            let e = refuse_unread(&names(&["blk.0.x.weight", name])).unwrap_err();
            let e = e.to_string();
            assert!(e.contains(name) && e.contains("weight scales"), "{e}");
        }
        let other = ["blk.0.attn_scale_gate.weight", "blk.0.attn_q.k_scale"];
        assert!(refuse_unread(&names(&other)).is_ok());
    }
}
