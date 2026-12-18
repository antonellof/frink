//! **`rope.dimension_sections` ON THE GENERIC PATH** -- what llama.cpp
//! does with M-RoPE sections on a text tower, per architecture, and what
//! that means for a rotation frink decides per architecture.
//!
//! # What it is
//!
//! `llama_hparams::use_mrope()` is `rope_sections[0] > 0 &&
//! rope_sections[1] > 0` (`llama-hparams.cpp:375-377`). The multimodal
//! converters write the sections for the text tower of a vision export
//! (`conversion/glm.py:26-27`), and `llama_model_rope_type` then answers
//! `LLAMA_ROPE_TYPE_MROPE` for the two GLM graphs instead of their text
//! layout (`llama-model.cpp:4084-4087` at `752103e9`). `qwen2vl` answers
//! MROPE and `qwen3vl`, `qwen35` and `qwen35moe` IMROPE whatever the
//! file says (`:4070-4082`), and read the sections REQUIRED.
//!
//! # What a text position rotates
//!
//! A token (not an embedding row) gets the four position streams
//! `[p, p, p, 0]` (`llama-batch.cpp:205-216`, "expand [p] to [p, p, p,
//! 0] for M-RoPE"). `ggml_mrope_cache_init` (`ggml-cpu/ops.cpp:
//! 6381-6450`) gives band `k` of the `n_rot / 2` the running angle of
//! one stream, picked by `sector = k % (s0 + s1 + s2 + s3)`:
//!
//! - MROPE: `t` below `s0`, `h` below `s0 + s1`, `w` below `s0 + s1 +
//!   s2`, else `e`;
//! - IMROPE (Qwen3-VL's interleave): `h` where `sector % 3 == 1 &&
//!   sector < 3 * s1`, `w` where `sector % 3 == 2 && sector < 3 * s2`,
//!   `t` where `sector % 3 == 0 && sector < 3 * s0`, else `e`.
//!
//! Each stream's angle starts at its position and is multiplied by
//! `theta_scale` once per band, the same running product as
//! `ggml_rope_cache_init`. So on text positions a band on `t`, `h` or
//! `w` is NEOX's band at `p`, bit for bit, and a band on `e` is at
//! position 0: angle 0, `cos` 1, `sin` 0, the pair unrotated. Whether
//! any band lands on `e` is a property of the sections:
//!
//! - Qwen2-VL and Qwen2.5-VL (`[16, 24, 24, 0]` over 64 bands), Qwen3.5
//!   (`[11, 11, 10, 0]` over 32): none, so NEOX everywhere;
//! - Qwen3-VL (`[24, 20, 20, 0]` over 64): bands 61 and 62, whose
//!   sectors are past `3 * 20` in the `h` and `w` slots, stay at 0.
//!
//! frink spells a band at position 0 as a per-band divisor of `+inf`
//! ([`text_rope_divisors`]), folded into `ModelConfig::rope_freqs`: every
//! RoPE body divides the band's angle by it, `angle / inf = 0` exactly,
//! and a divisor of 1 on every other band leaves NEOX's angle as it was.
//! That is text positions only: an image row's three streams differ,
//! which the decode-with-image step needs a real per-stream rotation for
//! (docs/plans/multimodal.md).
//!
//! Measured on libllama at `752103e9`: `qwen2vl_text_tiny`'s `[2, 2, 2,
//! 0]` and the same file with `[6, 0, 0, 0]` give byte-identical logits
//! (no band on `e` either way), and `qwen2vl_sections_tiny` /
//! `qwen3vl_sections_tiny` (a band on `e`) are matched by frink only
//! with that band unrotated (`tests/qwen2vl_graphs.rs`,
//! `tests/qwen3vl_graphs.rs`).
//!
//! # The NORM case
//!
//! - `glm4moe` is NEOX without sections and NEOX with them; libllama's
//!   logits on `tests/fixtures/glm4moe_mrope_tiny.gguf` are byte for
//!   byte the plain file's (measured, `tests/glm4moe_graphs.rs`). SERVED.
//! - `glm4` is NORM without sections (`llama-model.cpp:4084-4085`), and the converter
//!   PERMUTES a sectioned file's Q/K weights to NEOX order
//!   (`glm.py:53-73,78-85`) because the M-RoPE kernel only speaks
//!   NEOX; libllama's logits on `tests/fixtures/glm4_mrope_tiny.gguf`
//!   differ from the plain file's by 0.72 (measured). A frink rope
//!   layout is a property of the architecture (`ArchPath::GenericGqa {
//!   rope }`), not of the file, so this file is REFUSED by name.
//!
//! # Reach -- MEASURED
//!
//! `grep -l ROPE_DIMENSION_SECTIONS src/models/*.cpp` over all 155
//! graphs is eleven files. On the generic path: the six rows of
//! [`MROPE_READERS`] and `ernie4-5.cpp:5`, which reads the sections into
//! hparams and rotates with `ggml_rope_ext` unconditionally
//! (`llama-model.cpp:3941` is an unconditional NORM arm), so for ERNIE
//! they are dead metadata and nothing here applies. The others are on
//! other engines or refused.

use frink_gguf::{GgufValue, TensorSource};

/// Which `ggml_rope_multi` mode a graph rotates with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiRope {
    /// `LLAMA_ROPE_TYPE_MROPE`: the streams in contiguous sections.
    Mrope,
    /// `LLAMA_ROPE_TYPE_IMROPE`: `t`, `h`, `w` interleaved band by band.
    Imrope,
}

/// What the generic path does with a file whose sections declare
/// M-RoPE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MropeOnText {
    /// The architecture's text layout is NEOX, and on text positions
    /// this mode is NEOX with the bands on the fourth stream at
    /// position 0 ([`text_rope_divisors`]): served, pinned against
    /// libllama.
    Neox(MultiRope),
    /// The architecture's text layout is NORM and the converter
    /// permuted the file to NEOX: refused, with the lines.
    RefusedNormBase,
}

/// When the graph rotates with `ggml_rope_multi`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SectionsRead {
    /// `get_key_or_arr(..., 4, true)` and a rope type that does not
    /// depend on the file: always multi, and a file without the key
    /// does not load.
    Required,
    /// `get_key_or_arr(..., 4, false)`, multi only when
    /// `use_mrope()`.
    WhenDeclared,
}

/// One generic-path graph that reads `rope.dimension_sections`.
#[derive(Debug, Clone, Copy)]
pub struct MropeReader {
    pub arch: &'static str,
    pub on_text: MropeOnText,
    pub sections: SectionsRead,
    pub lines: &'static str,
}

/// The generic-path graphs whose rotation the sections decide.
pub const MROPE_READERS: &[MropeReader] = &[
    MropeReader {
        arch: "glm4moe",
        on_text: MropeOnText::Neox(MultiRope::Mrope),
        sections: SectionsRead::WhenDeclared,
        lines: "src/models/glm4-moe.cpp:6,145,188; llama-model.cpp:4086-4087",
    },
    MropeReader {
        arch: "glm4",
        on_text: MropeOnText::RefusedNormBase,
        sections: SectionsRead::WhenDeclared,
        lines: "src/models/glm4.cpp:5,112-119; llama-model.cpp:4084-4085; conversion/glm.py:53-85",
    },
    // `qwen35.cpp:6` reads the sections as REQUIRED and its full
    // attention (`:346-347`) rotates with `ggml_rope_multi` in IMROPE
    // mode over `rope.dimension_count` bands, the layout its converter
    // writes (`conversion/qwen.py:378`, partial).
    MropeReader {
        arch: "qwen35",
        on_text: MropeOnText::Neox(MultiRope::Imrope),
        sections: SectionsRead::Required,
        lines: "src/models/qwen35.cpp:6,346-347; llama-model.cpp:4073-4082",
    },
    MropeReader {
        arch: "qwen35moe",
        on_text: MropeOnText::Neox(MultiRope::Imrope),
        sections: SectionsRead::Required,
        lines: "src/models/qwen35moe.cpp:9; llama-model.cpp:4073-4082",
    },
    // Qwen2-VL and Qwen2.5-VL: one text graph (`conversion/qwenvl.py:
    // 14-22` writes both as `qwen2vl`).
    MropeReader {
        arch: "qwen2vl",
        on_text: MropeOnText::Neox(MultiRope::Mrope),
        sections: SectionsRead::Required,
        lines: "src/models/qwen2vl.cpp:5,75-76; llama-model.cpp:4070-4072",
    },
    MropeReader {
        arch: "qwen3vl",
        on_text: MropeOnText::Neox(MultiRope::Imrope),
        sections: SectionsRead::Required,
        lines: "src/models/qwen3vl.cpp:5,107,112; llama-model.cpp:4073-4082",
    },
];

fn reader(arch: &str) -> Option<&'static MropeReader> {
    MROPE_READERS.iter().find(|r| r.arch == arch)
}

/// `{arch}.rope.dimension_sections` as `get_key_or_arr(key, sections,
/// 4, ...)` reads it into an `std::array<int, 4>`
/// (`llama-model-loader.cpp:467-505`): an array of exactly four
/// `int32` / `uint32` / `bool` values, or one `int32` repeated four
/// times. `Ok(None)` when the key is absent; `Err` names the throw for
/// anything else upstream does not load. A value that does not fit an
/// `int` (negative, or a `uint32` past `i32::MAX`) is refused too: the
/// sections would be negative in ggml's sector arithmetic.
pub fn read_sections(file: &impl TensorSource, arch: &str) -> Result<Option<[u32; 4]>, String> {
    let key = format!("{arch}.rope.dimension_sections");
    let as_section = |v: &GgufValue| -> Result<u32, String> {
        let n: i64 = match v {
            GgufValue::I32(n) => i64::from(*n),
            GgufValue::U32(n) => i64::from(*n),
            GgufValue::Bool(b) => i64::from(*b),
            other => {
                return Err(format!(
                    "`{key}` holds {other:?}: llama-model-loader.cpp:368-382 throws \
                     (\"wrong array element type\")"
                ))
            }
        };
        u32::try_from(n)
            .ok()
            .filter(|&s| s <= i32::MAX as u32)
            .ok_or_else(|| format!("`{key}` holds {n}, which is not a section width"))
    };
    match file.metadata(&key) {
        None => Ok(None),
        Some(GgufValue::Array(items)) if items.len() == 4 => {
            let mut out = [0u32; 4];
            for (slot, item) in out.iter_mut().zip(items) {
                *slot = as_section(item)?;
            }
            Ok(Some(out))
        }
        Some(GgufValue::Array(items)) => Err(format!(
            "`{key}` has {} entries: llama-model-loader.cpp:485-487 throws (\"wrong array \
             length; expected 4\")",
            items.len()
        )),
        Some(GgufValue::I32(n)) => {
            let s = as_section(&GgufValue::I32(*n))?;
            Ok(Some([s; 4]))
        }
        Some(other) => Err(format!(
            "`{key}` is {other:?}: a scalar must be an int32 (llama-model-loader.cpp:492-503)"
        )),
    }
}

/// Whether band `band` (of `n_rot / 2`) takes its angle from the fourth
/// position stream, `e`, under `mode` and `sections`: the last arm of
/// `ggml_mrope_cache_init`'s stream choice (`ggml-cpu/ops.cpp:
/// 6417-6437`). `sections` must not sum to zero.
pub fn band_on_fourth_stream(mode: MultiRope, sections: [u32; 4], band: usize) -> bool {
    let [s0, s1, s2, s3] = sections.map(|s| s as usize);
    let sector = band % (s0 + s1 + s2 + s3);
    match mode {
        MultiRope::Mrope => sector >= s0 + s1 + s2,
        MultiRope::Imrope => {
            let h = sector % 3 == 1 && sector < 3 * s1;
            let w = sector % 3 == 2 && sector < 3 * s2;
            let t = sector.is_multiple_of(3) && sector < 3 * s0;
            !(h || w || t)
        }
    }
}

/// The per-band divisors that make NEOX rotation equal `mode` on text
/// positions: `+inf` on a band that takes the fourth stream (position
/// 0, so angle `p * scale^k / inf = 0`, the pair unrotated, as ggml's
/// `0 * scale^k`), 1 on every other. `None` when no band does, so the
/// rotation is NEOX unchanged.
pub fn text_band_divisors(mode: MultiRope, sections: [u32; 4], n_bands: usize) -> Option<Vec<f32>> {
    let on_e: Vec<bool> = (0..n_bands)
        .map(|k| band_on_fourth_stream(mode, sections, k))
        .collect();
    on_e.contains(&true).then(|| {
        on_e.into_iter()
            .map(|e| if e { f32::INFINITY } else { 1.0 })
            .collect()
    })
}

/// What a generic-path file's sections do to its text rotation: the
/// divisors of [`text_band_divisors`] to fold into the per-band factors,
/// `None` when the rotation is plain NEOX, `Err` for what upstream does
/// not load or aborts on.
///
/// `head_dim` is ggml's `ne0` and `n_rot` the rotated width. Upstream's
/// aborts: `ggml_rope_multi` asserts one of the first three sections is
/// nonzero (`ggml-cpu/ops.cpp:6542-6544`) and the sections' sum at most
/// `ne0` (`:6393`).
pub fn text_rope_divisors(
    file: &impl TensorSource,
    arch: &str,
    head_dim: usize,
    n_rot: usize,
) -> Result<Option<Vec<f32>>, String> {
    let Some(reader) = reader(arch) else {
        return Ok(None);
    };
    let key = format!("{arch}.rope.dimension_sections");
    let sections = match (read_sections(file, arch)?, reader.sections) {
        (Some(s), _) => s,
        (None, SectionsRead::Required) => {
            return Err(format!(
                "`{key}` is absent: {} reads it REQUIRED",
                reader.lines
            ))
        }
        (None, SectionsRead::WhenDeclared) => return Ok(None),
    };
    let MropeOnText::Neox(mode) = reader.on_text else {
        // Refused by `mrope_refusal` when it declares M-RoPE.
        return Ok(None);
    };
    let multi = match reader.sections {
        SectionsRead::Required => true,
        SectionsRead::WhenDeclared => sections[0] > 0 && sections[1] > 0,
    };
    if !multi {
        return Ok(None);
    }
    if sections[..3].iter().all(|&s| s == 0) {
        return Err(format!(
            "`{key}` is {sections:?}: ggml_rope_multi asserts one of the first three is \
             nonzero (ggml-cpu/ops.cpp:6542-6544)"
        ));
    }
    let sum: u64 = sections.iter().map(|&s| u64::from(s)).sum();
    if sum > head_dim as u64 {
        return Err(format!(
            "`{key}` is {sections:?}, {sum} in all, past the head width {head_dim}: \
             ggml_mrope_cache_init asserts the sections fit it (ggml-cpu/ops.cpp:6393)"
        ));
    }
    Ok(text_band_divisors(mode, sections, n_rot / 2))
}

/// `llama_hparams::use_mrope()` for a file.
pub fn declares_mrope(file: &impl TensorSource, arch: &str) -> bool {
    match file.metadata(&format!("{arch}.rope.dimension_sections")) {
        Some(GgufValue::Array(items)) => {
            let at = |i: usize| items.get(i).and_then(GgufValue::as_u64).unwrap_or(0);
            at(0) > 0 && at(1) > 0
        }
        _ => false,
    }
}

/// The refusal reason for a file that declares M-RoPE on an
/// architecture whose text rotation is not what M-RoPE computes, or
/// `None` when the file may be run.
pub fn mrope_refusal(file: &impl TensorSource, arch: &str) -> Option<String> {
    let reader = reader(arch)?;
    if reader.on_text != MropeOnText::RefusedNormBase || !declares_mrope(file, arch) {
        return None;
    }
    let lines = reader.lines;
    Some(format!(
        "`{arch}.rope.dimension_sections` declares M-RoPE (a vision export's text tower): \
         llama.cpp rotates this file with LLAMA_ROPE_TYPE_MROPE over Q/K weights the converter \
         permuted to NEOX order, where the text-only `{arch}` rotates NORM ({lines}). frink \
         decides the rotation per architecture, so it stops rather than rotate the wrong pairs \
         of every head; libllama's logits for such a file differ from the unpermuted file's by \
         0.72 (measured on tests/fixtures/glm4_mrope_tiny.gguf)"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;

    #[test]
    fn every_reader_is_a_generic_row_with_the_matching_text_layout() {
        for r in MROPE_READERS {
            let arch = r.arch;
            let profile = crate::capability::resolve_profile(arch).unwrap_or_else(|| {
                panic!("`{arch}` ({}) is not a registered architecture", r.lines)
            });
            let crate::capability::ArchPath::GenericGqa { rope } = profile.path else {
                panic!("`{arch}` is not on the generic path");
            };
            // The decision follows from the text layout, and the table
            // must say the same thing the profile does.
            match r.on_text {
                MropeOnText::Neox(_) => {
                    assert_eq!(rope, crate::config::RopeLayout::Neox, "{arch}")
                }
                MropeOnText::RefusedNormBase => {
                    assert_eq!(rope, crate::config::RopeLayout::Norm, "{arch}")
                }
            }
            assert!(
                crate::capability::AUDITED_GENERIC_GQA.contains(&arch),
                "{arch}"
            );
        }
    }

    fn on_e(mode: MultiRope, sections: [u32; 4], n_bands: usize) -> Vec<usize> {
        (0..n_bands)
            .filter(|&k| band_on_fourth_stream(mode, sections, k))
            .collect()
    }

    /// The real checkpoints' sections, worked by hand through
    /// `ggml_mrope_cache_init`: Qwen3-VL's interleave leaves bands 61
    /// and 62 on the fourth stream (sectors past `3 * 20` in the `h`
    /// and `w` slots), where Hugging Face's rotates them on `t`;
    /// Qwen2-VL's sections and Qwen3.5's cover every band.
    #[test]
    fn the_real_sections_put_only_qwen3_vl_bands_61_and_62_at_position_0() {
        assert_eq!(on_e(MultiRope::Imrope, [24, 20, 20, 0], 64), [61, 62]);
        assert_eq!(
            on_e(MultiRope::Mrope, [16, 24, 24, 0], 64),
            [] as [usize; 0]
        );
        assert_eq!(
            on_e(MultiRope::Imrope, [11, 11, 10, 0], 32),
            [] as [usize; 0]
        );
        // The same sections contiguous: nothing past `s0 + s1 + s2`.
        assert_eq!(
            on_e(MultiRope::Mrope, [24, 20, 20, 0], 64),
            [] as [usize; 0]
        );
    }

    /// The fixtures' sections (`scripts/make_qwen2vl_mmproj_fixture.py`):
    /// each mode leaves a different band at 0, so a frink that took the
    /// other mode's rule, or none, rotates a band libllama does not.
    #[test]
    fn the_fixture_sections_tell_the_two_modes_apart() {
        // MROPE [1, 2, 1, 1]: sectors t h h w e, band 5 wraps to t.
        assert_eq!(on_e(MultiRope::Mrope, [1, 2, 1, 1], 6), [4]);
        assert_eq!(on_e(MultiRope::Imrope, [1, 2, 1, 1], 6), [3]);
        // IMROPE [3, 1, 1, 0]: sectors t h w t e, band 5 wraps to t.
        assert_eq!(on_e(MultiRope::Imrope, [3, 1, 1, 0], 6), [4]);
        assert_eq!(on_e(MultiRope::Mrope, [3, 1, 1, 0], 6), [] as [usize; 0]);
        // The pairing fixtures' [2, 2, 2, 0]: none in either mode.
        assert_eq!(on_e(MultiRope::Mrope, [2, 2, 2, 0], 6), [] as [usize; 0]);
        assert_eq!(on_e(MultiRope::Imrope, [2, 2, 2, 0], 6), [] as [usize; 0]);
    }

    /// A band at position 0 is an infinite divisor and every other a
    /// divisor of one; with none, no divisors at all.
    #[test]
    fn a_band_on_the_fourth_stream_divides_by_infinity_and_no_other_band_moves() {
        let d = text_band_divisors(MultiRope::Mrope, [1, 2, 1, 1], 6).expect("band 4");
        assert_eq!(d, [1.0, 1.0, 1.0, 1.0, f32::INFINITY, 1.0]);
        assert_eq!(text_band_divisors(MultiRope::Mrope, [2, 2, 2, 0], 6), None);
    }

    fn sections(v: GgufValue) -> StubSource {
        StubSource::with_tensors(&[]).with_key("qwen2vl.rope.dimension_sections", v)
    }

    fn arr(v: &[i32]) -> GgufValue {
        GgufValue::Array(v.iter().map(|&n| GgufValue::I32(n)).collect())
    }

    /// `get_key_or_arr`'s two forms load and every throw is refused.
    #[test]
    fn the_sections_are_read_as_get_key_or_arr_reads_them() {
        let read = |v| read_sections(&sections(v), "qwen2vl");
        assert_eq!(read(arr(&[16, 24, 24, 0])), Ok(Some([16, 24, 24, 0])));
        assert_eq!(read(GgufValue::I32(3)), Ok(Some([3; 4])));
        assert_eq!(
            read(GgufValue::Array(vec![GgufValue::U32(1); 4])),
            Ok(Some([1; 4]))
        );
        for (v, want) in [
            (arr(&[16, 24, 24]), "3 entries"),
            (arr(&[16, -1, 24, 0]), "holds -1"),
            (GgufValue::U32(3), "a scalar must be an int32"),
            (
                GgufValue::Array(vec![GgufValue::F32(1.0); 4]),
                "wrong array element type",
            ),
        ] {
            let got = read(v);
            assert!(
                got.as_ref().is_err_and(|e| e.contains(want)),
                "{got:?} should name {want:?}"
            );
        }
        let absent = StubSource::with_tensors(&[]);
        assert_eq!(read_sections(&absent, "qwen2vl"), Ok(None));
    }

    /// A REQUIRED reader refuses a file without the key, and ggml's two
    /// asserts refuse sections it would abort on; a `WhenDeclared`
    /// reader without the key is plain NEOX.
    #[test]
    fn upstream_throws_and_aborts_on_the_sections_are_refused() {
        let absent = StubSource::with_tensors(&[]);
        let err = text_rope_divisors(&absent, "qwen2vl", 12, 12).unwrap_err();
        assert!(err.contains("REQUIRED"), "{err}");
        assert_eq!(text_rope_divisors(&absent, "glm4moe", 12, 12), Ok(None));
        let err = text_rope_divisors(&sections(arr(&[0, 0, 0, 2])), "qwen2vl", 12, 12);
        assert!(err.is_err_and(|e| e.contains("6542-6544")));
        let err = text_rope_divisors(&sections(arr(&[4, 4, 4, 1])), "qwen2vl", 12, 12);
        assert!(err.is_err_and(|e| e.contains("past the head width 12")));
        assert_eq!(
            text_rope_divisors(&sections(arr(&[1, 2, 1, 1])), "qwen2vl", 12, 12)
                .unwrap()
                .map(|d| d[4]),
            Some(f32::INFINITY)
        );
        // Not a reader: untouched whatever the key says.
        assert_eq!(text_rope_divisors(&absent, "llama", 12, 12), Ok(None));
    }
}
