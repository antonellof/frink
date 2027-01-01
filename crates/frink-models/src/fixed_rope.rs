//! A rotation the graph fixes, whatever the file or the command line says.
//!
//! Two graphs override `llama_model::get_rope_params` with the values of a
//! plain `ggml_rope`: no scaling, no YaRN, no factors, and a base of 10000.
//! `cogvlm.cpp:49-63` writes that base in place of the model's;
//! `deepseek2ocr.cpp:77-92` leaves the model's, and its graph aborts unless it
//! is 10000 (`deepseek2.cpp:479`). The second also turns the whole head,
//! whatever `rope.dimension_count` says (`:80`): its converter writes
//! `qk_rope_head_dim` there, a width of the MLA attention this model has not.
//! `cogvlm`'s graph asserts the two are equal (`cogvlm.cpp:75`).
//!
//! What upstream would ignore is refused here: a flag that does nothing, and a
//! scaling no converter writes for either, which for `deepseek2-ocr` would not
//! turn the rows but still scale the scores (`deepseek2.cpp:435-439`).

use frink_gguf::TensorSource;

use crate::loader::rope_scaling::{declared_factor, scaling_type};
use crate::rope_overrides::RopeOverrides;

/// The base both graphs rotate at.
pub const BASE: f32 = 10_000.0;

/// What the graph does with the model's own base.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileBase {
    /// Never read: [`BASE`] is a literal.
    Ignored,
    /// The graph aborts unless it is [`BASE`].
    MustBeTheSame,
}

/// A graph's row (module doc).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedRope {
    pub file_base: FileBase,
    pub lines: &'static str,
}

impl FixedRope {
    /// Why this graph does not run `file` under `overrides` as either asks.
    pub fn refusal(
        self,
        file: &impl TensorSource,
        arch: &str,
        overrides: &RopeOverrides,
    ) -> Option<String> {
        let lines = self.lines;
        if !overrides.is_empty() {
            return Some(format!(
                "{} has no effect on `{arch}`: its graph rotates at {BASE} with no scaling \
                 ({lines})",
                overrides.flags()
            ));
        }
        let base = file.metadata_f32(&format!("{arch}.rope.freq_base"));
        if self.file_base == FileBase::MustBeTheSame && base.is_some_and(|b| b != BASE) {
            return Some(format!(
                "`{arch}.rope.freq_base` is {}: the graph asserts {BASE} ({lines})",
                base.unwrap_or_default()
            ));
        }
        let keys = ["attn_factor", "yarn_attn_factor", "yarn_ext_factor"];
        let kind = scaling_type(file, arch);
        let scaled = !["none", "linear"].contains(&kind)
            || declared_factor(file, arch).is_some_and(|f| f != 1.0)
            || keys
                .iter()
                .any(|k| file.metadata(&format!("{arch}.rope.scaling.{k}")).is_some());
        scaled.then(|| {
            format!(
                "the file declares a RoPE scaling (`{arch}.rope.scaling.*`, type {kind:?}), and \
                 the graph rotates without any ({lines})"
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;
    use frink_gguf::GgufValue;

    const OCR: &str = "deepseek2-ocr";

    fn refused(arch: &str, keys: &[(&str, GgufValue)], ov: &RopeOverrides) -> Option<String> {
        let row = crate::models::ArchFacts::of(arch).scaling.fixed_rope;
        let file = keys
            .iter()
            .fold(StubSource::with_tensors(&[]), |f, (k, v)| {
                f.with_key(&format!("{arch}.{k}"), v.clone())
            });
        row.expect("a fixed rotation").refusal(&file, arch, ov)
    }

    #[test]
    fn a_base_is_ignored_or_must_be_the_graphs() {
        let at = |b: f32| [("rope.freq_base", GgufValue::F32(b))];
        assert_eq!(refused("cogvlm", &at(500.0), &RopeOverrides::NONE), None);
        assert_eq!(refused(OCR, &at(BASE), &RopeOverrides::NONE), None);
        assert_eq!(refused(OCR, &[], &RopeOverrides::NONE), None);
        let why = refused(OCR, &at(500.0), &RopeOverrides::NONE).expect("refused");
        assert!(why.contains("deepseek2.cpp:479"), "{why}");
    }

    #[test]
    fn a_scaling_and_a_flag_are_refused_by_name() {
        let factor = |f| ("rope.scaling.factor", GgufValue::F32(f));
        let kind = |k: &str| ("rope.scaling.type", GgufValue::String(k.into()));
        for arch in ["cogvlm", OCR] {
            let none = RopeOverrides::NONE;
            assert_eq!(refused(arch, &[factor(1.0)], &none), None);
            assert_eq!(refused(arch, &[kind("none")], &none), None);
            for keys in [
                vec![factor(2.0)],
                vec![kind("yarn"), factor(1.0)],
                vec![("rope.scaling.attn_factor", GgufValue::F32(1.3))],
            ] {
                let why = refused(arch, &keys, &none).expect("refused");
                assert!(why.contains("rope.scaling"), "{why}");
            }
            let flag = RopeOverrides {
                freq_base: Some(500.0),
                ..none
            };
            let why = refused(arch, &[], &flag).expect("refused");
            assert!(why.contains("--rope-freq-base"), "{why}");
        }
    }
}
