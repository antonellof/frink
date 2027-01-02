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
//! MROPE and `qwen3vl`, `qwen3vlmoe`, `qwen35` and `qwen35moe` IMROPE
//! whatever the file says (`:4070-4082`), and read the sections REQUIRED.
//! `paddleocr` answers MROPE too; its read is optional, and a file without
//! them aborts in ggml.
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
//! Which stream each band reads is ONE table, [`band_stream`], and both
//! rotations frink runs are derived from it:
//!
//! - a TOKEN's rotation: frink spells a band at position 0 as a per-band
//!   divisor of `+inf` ([`MropeRotation::text_divisors`]), folded into
//!   `ModelConfig::rope_freqs`: every RoPE body divides the band's angle
//!   by it, `angle / inf = 0` exactly, and a divisor of 1 on every other
//!   band leaves NEOX's angle as it was;
//! - an EMBEDDING ROW's rotation (an image's, `MTMD_POS_TYPE_MROPE`):
//!   its streams are `[t, y, x, 0]`, which differ, so each band is
//!   turned by its own stream's running angle
//!   (`frink_core::attention::apply_mrope`, `ggml_mrope_cache_init`'s
//!   four running products) over [`MropeRotation::band_stream`]. The
//!   `+inf` divisors stay folded: the fourth stream of every Qwen-VL row
//!   is 0 (`mtmd_image_tokens_get_decoder_pos`, `pos.z = 0`), and `0 /
//!   inf` is the `0` ggml computes. A section order that would put
//!   another stream there is refused ([`section_order_refusal`]).
//!
//! On `[p, p, p, 0]` the two are the same rotation bit for bit
//! (`frink_core::attention::rope`'s tests, and
//! `token_and_row_rotations_agree_on_text_positions` below).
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
    /// position 0 ([`MropeRotation::text_divisors`]): served, pinned against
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

/// Whether a graph decodes embedding rows (an image's, through
/// `mtmd_helper_eval_chunks`) in frink, and what their width is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingRowsRule {
    /// Not held to libmtmd here: embedding rows are refused by name.
    Refused,
    /// Rows of `n_embd` (`qwen2vl`).
    Plain,
    /// Rows of `n_embd * (1 + n_deepstack_layers)` (`qwen3vl`,
    /// `llama-hparams.cpp:118-130`): slice `il + 1` of a row is added to
    /// the hidden state after layer `il` (`qwen3vl.cpp:150-154`).
    Deepstack,
}

/// One generic-path graph that reads `rope.dimension_sections`.
#[derive(Debug, Clone, Copy)]
pub struct MropeReader {
    pub arch: &'static str,
    pub on_text: MropeOnText,
    pub sections: SectionsRead,
    pub embedding_rows: EmbeddingRowsRule,
    pub lines: &'static str,
}

/// The generic-path graphs whose rotation the sections decide.
pub const MROPE_READERS: &[MropeReader] = &[
    MropeReader {
        arch: "glm4moe",
        on_text: MropeOnText::Neox(MultiRope::Mrope),
        sections: SectionsRead::WhenDeclared,
        embedding_rows: EmbeddingRowsRule::Refused,
        lines: "src/models/glm4-moe.cpp:6,145,188; llama-model.cpp:4086-4087",
    },
    MropeReader {
        arch: "glm4",
        on_text: MropeOnText::RefusedNormBase,
        sections: SectionsRead::WhenDeclared,
        embedding_rows: EmbeddingRowsRule::Refused,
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
        embedding_rows: EmbeddingRowsRule::Refused,
        lines: "src/models/qwen35.cpp:6,346-347; llama-model.cpp:4073-4082",
    },
    MropeReader {
        arch: "qwen35moe",
        on_text: MropeOnText::Neox(MultiRope::Imrope),
        sections: SectionsRead::Required,
        embedding_rows: EmbeddingRowsRule::Refused,
        lines: "src/models/qwen35moe.cpp:9; llama-model.cpp:4073-4082",
    },
    // On its own engine (`crate::models::qwen4exp`): the full attention
    // and the indexer's queries and pooled keys rotate alike.
    MropeReader {
        arch: "qwen4exp",
        on_text: MropeOnText::Neox(MultiRope::Imrope),
        sections: SectionsRead::Required,
        embedding_rows: EmbeddingRowsRule::Plain,
        lines: "src/models/qwen4exp.cpp:52,1099,1165,1410; llama-model.cpp:4073-4082",
    },
    // Qwen2-VL and Qwen2.5-VL: one text graph (`conversion/qwenvl.py:
    // 14-22` writes both as `qwen2vl`).
    MropeReader {
        arch: "qwen2vl",
        on_text: MropeOnText::Neox(MultiRope::Mrope),
        sections: SectionsRead::Required,
        embedding_rows: EmbeddingRowsRule::Plain,
        lines: "src/models/qwen2vl.cpp:5,75-76; llama-model.cpp:4070-4072",
    },
    // The loader's read is optional and the rope type is MROPE all the
    // same, so a file without the key aborts in ggml.
    MropeReader {
        arch: "paddleocr",
        on_text: MropeOnText::Neox(MultiRope::Mrope),
        sections: SectionsRead::Required,
        embedding_rows: EmbeddingRowsRule::Refused,
        lines: "src/models/ernie4-5.cpp:5; llama-model.cpp:3648-3650; ggml-cpu/ops.cpp:6572",
    },
    MropeReader {
        arch: "qwen3vl",
        on_text: MropeOnText::Neox(MultiRope::Imrope),
        sections: SectionsRead::Required,
        embedding_rows: EmbeddingRowsRule::Deepstack,
        lines: "src/models/qwen3vl.cpp:5,107,112; llama-model.cpp:4073-4082",
    },
    MropeReader {
        arch: "qwen3vlmoe",
        on_text: MropeOnText::Neox(MultiRope::Imrope),
        sections: SectionsRead::Required,
        embedding_rows: EmbeddingRowsRule::Deepstack,
        lines: "src/models/qwen3vlmoe.cpp:5,107,112; llama-model.cpp:3651-3659",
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

/// The position stream band `band` (of `n_rot / 2`) takes its angle
/// from under `mode` and `sections`: 0 `t`, 1 `h` (an image row's `y`),
/// 2 `w` (its `x`), 3 `e`. `ggml_mrope_cache_init`'s choice
/// (`ggml-cpu/ops.cpp:6406-6437` at `752103e9`), the one table both
/// rotations are derived from (module docs). `sections` must not sum to
/// zero.
pub fn band_stream(mode: MultiRope, sections: [u32; 4], band: usize) -> u8 {
    let [s0, s1, s2, s3] = sections.map(|s| s as usize);
    let sector = band % (s0 + s1 + s2 + s3);
    match mode {
        MultiRope::Mrope => {
            if sector < s0 {
                0
            } else if sector < s0 + s1 {
                1
            } else if sector < s0 + s1 + s2 {
                2
            } else {
                3
            }
        }
        // The order of upstream's `if` chain: `h`, then `w`, then `t`.
        MultiRope::Imrope => {
            if sector % 3 == 1 && sector < 3 * s1 {
                1
            } else if sector % 3 == 2 && sector < 3 * s2 {
                2
            } else if sector.is_multiple_of(3) && sector < 3 * s0 {
                0
            } else {
                3
            }
        }
    }
}

/// Whether band `band` takes its angle from the fourth position stream,
/// `e`: [`band_stream`] is 3.
pub fn band_on_fourth_stream(mode: MultiRope, sections: [u32; 4], band: usize) -> bool {
    band_stream(mode, sections, band) == 3
}

/// The per-band divisors that make NEOX rotation equal `mode` on text
/// positions: `+inf` on a band that takes the fourth stream (position
/// 0, so angle `p * scale^k / inf = 0`, the pair unrotated, as ggml's
/// `0 * scale^k`), 1 on every other. `None` when no band does, so the
/// rotation is NEOX unchanged.
pub fn text_band_divisors(mode: MultiRope, sections: [u32; 4], n_bands: usize) -> Option<Vec<f32>> {
    divisors_of(&streams(mode, sections, n_bands))
}

fn streams(mode: MultiRope, sections: [u32; 4], n_bands: usize) -> Vec<u8> {
    (0..n_bands)
        .map(|k| band_stream(mode, sections, k))
        .collect()
}

fn divisors_of(band_stream: &[u8]) -> Option<Vec<f32>> {
    band_stream.contains(&3).then(|| {
        band_stream
            .iter()
            .map(|&s| if s == 3 { f32::INFINITY } else { 1.0 })
            .collect()
    })
}

/// What `n_embd_inp` an embedding row of this graph has, and whether the
/// graph decodes such rows here at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbeddingRows {
    /// `n_deepstack_layers`: 0 for a [`EmbeddingRowsRule::Plain`] graph.
    pub n_deepstack_layers: usize,
}

/// A generic-path file's M-RoPE, as its graph rotates it.
#[derive(Debug, Clone, PartialEq)]
pub struct MropeRotation {
    pub mode: MultiRope,
    pub sections: [u32; 4],
    /// [`band_stream`] for each of the `n_rot / 2` bands.
    pub band_stream: std::sync::Arc<[u8]>,
    /// `Some` when embedding rows are decoded through this graph
    /// ([`EmbeddingRowsRule`]), `None` when they are refused.
    pub embedding_rows: Option<EmbeddingRows>,
}

impl MropeRotation {
    /// A token's rotation as divisors to fold into the per-band factors
    /// ([`text_band_divisors`]), `None` when it is plain NEOX.
    pub fn text_divisors(&self) -> Option<Vec<f32>> {
        divisors_of(&self.band_stream)
    }
}

/// What a generic-path file's sections do to its rotation: `None` when
/// the rotation is plain NEOX (no reader, or a `WhenDeclared` reader
/// whose file does not declare M-RoPE), `Err` for what upstream does not
/// load or aborts on.
///
/// `head_dim` is ggml's `ne0` and `n_rot` the rotated width. Upstream's
/// aborts: `ggml_rope_multi` asserts one of the first three sections is
/// nonzero (`ggml-cpu/ops.cpp:6542-6544`) and the sections' sum at most
/// `ne0` (`:6393`).
pub fn read_rotation(
    file: &impl TensorSource,
    arch: &str,
    head_dim: usize,
    n_rot: usize,
) -> Result<Option<MropeRotation>, String> {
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
    let embedding_rows = match reader.embedding_rows {
        EmbeddingRowsRule::Refused => None,
        EmbeddingRowsRule::Plain => Some(EmbeddingRows {
            n_deepstack_layers: 0,
        }),
        // `qwen3vl.cpp:4`: optional, 0 when absent.
        EmbeddingRowsRule::Deepstack => Some(EmbeddingRows {
            n_deepstack_layers: file
                .metadata_u64(&format!("{arch}.n_deepstack_layers"))
                .unwrap_or(0) as usize,
        }),
    };
    Ok(Some(MropeRotation {
        mode,
        sections,
        band_stream: streams(mode, sections, n_rot / 2).into(),
        embedding_rows,
    }))
}

/// `{arch}.rope.section_order` as `llama_model::load_hparams` reads it
/// (`llama-model.cpp:1752-1757,1847-1849` at `752103e9`), for every
/// architecture: `None` when the file may be run.
///
/// The key is optional, `"tyxz"` by default. `"zyxt"` swaps an
/// embedding row's first and fourth streams before the rotation
/// (`llm_graph_input_pos::set_input`, `llama-graph.cpp:270-302`); a
/// token's streams are never permuted. Only `conversion/minicpm.py:267`
/// writes it, for MiniCPM-V 4.7, which frink does not serve, and frink
/// builds only `"tyxz"`: under `"zyxt"` an image row's fourth stream
/// would hold its `t`, which the `+inf` divisors of
/// [`MropeRotation::text_divisors`] would zero. Any other value is an
/// unknown order upstream throws on, and `"zyxt"` on a graph without
/// M-RoPE throws too.
pub fn section_order_refusal(file: &impl TensorSource, arch: &str) -> Option<String> {
    let key = format!("{arch}.rope.section_order");
    let value = file.metadata(&key)?;
    let order = match value.as_str() {
        Some(o) => o,
        None => {
            return Some(format!(
                "`{key}` is {value:?}, not a string (llama-model.cpp:1753 reads a string)"
            ))
        }
    };
    match order {
        "tyxz" => None,
        "zyxt" => Some(format!(
            "`{key}` is \"zyxt\": it permutes an embedding row's position streams \
             (llama-graph.cpp:270-302), and frink builds only \"tyxz\"; on a graph without \
             M-RoPE llama-model.cpp:1847-1849 throws"
        )),
        other => Some(format!(
            "`{key}` is {other:?}: llama-model.cpp:1755-1757 throws (\"unknown rope section \
             order\")"
        )),
    }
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
    fn every_reader_is_a_served_row_with_the_matching_text_layout() {
        for r in MROPE_READERS {
            let arch = r.arch;
            let profile = crate::capability::resolve_profile(arch).unwrap_or_else(|| {
                panic!("`{arch}` ({}) is not a registered architecture", r.lines)
            });
            let rope = match profile.path {
                crate::capability::ArchPath::GenericGqa { rope } => rope,
                _ if arch == crate::QWEN4EXP_ARCH => profile.rope,
                _ => panic!("`{arch}` is not on the generic path"),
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
                crate::capability::AUDITED_GENERIC_GQA.contains(&arch)
                    || arch == crate::QWEN4EXP_ARCH,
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
    fn text_rope_divisors(
        file: &StubSource,
        arch: &str,
        head_dim: usize,
        n_rot: usize,
    ) -> Result<Option<Vec<f32>>, String> {
        read_rotation(file, arch, head_dim, n_rot).map(|r| r.and_then(|r| r.text_divisors()))
    }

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

    /// Qwen2-VL's contiguous sections and Qwen3-VL's interleave, band by
    /// band as `ggml_mrope_cache_init` picks them: rows on `h`, columns
    /// on `w`, so an image row's `y` and `x` turn different bands.
    #[test]
    fn each_band_reads_the_stream_ggml_gives_it() {
        let q2 = streams(MultiRope::Mrope, [16, 24, 24, 0], 64);
        assert!(q2[..16].iter().all(|&s| s == 0));
        assert!(q2[16..40].iter().all(|&s| s == 1));
        assert!(q2[40..].iter().all(|&s| s == 2));
        let q3 = streams(MultiRope::Imrope, [24, 20, 20, 0], 64);
        assert_eq!(&q3[..6], [0, 1, 2, 0, 1, 2]);
        assert_eq!(&q3[57..], [0, 1, 2, 0, 3, 3, 0]);
        // The fixtures': t h h w e | t, and t h w t e | t.
        assert_eq!(
            streams(MultiRope::Mrope, [1, 2, 1, 1], 6),
            [0, 1, 1, 2, 3, 0]
        );
        assert_eq!(
            streams(MultiRope::Imrope, [3, 1, 1, 0], 6),
            [0, 1, 2, 0, 3, 0]
        );
        assert_eq!(
            streams(MultiRope::Mrope, [2, 2, 2, 0], 6),
            [0, 0, 1, 1, 2, 2]
        );
    }

    /// A token's rotation (NEOX over the `+inf` divisors) and an
    /// embedding row's (each band at its own stream) are derived from
    /// one table, and on a token's streams `[p, p, p, 0]` they are the
    /// same rotation bit for bit, so text decoded beside an image is
    /// rotated as step 4a rotated it.
    #[test]
    fn token_and_row_rotations_agree_on_text_positions() {
        use frink_core::attention::{apply_mrope, apply_rope_with_freq_factors};
        for (mode, sections) in [
            (MultiRope::Mrope, [1, 2, 1, 1]),
            (MultiRope::Imrope, [3, 1, 1, 0]),
            (MultiRope::Imrope, [24, 20, 20, 0]),
            (MultiRope::Mrope, [2, 2, 2, 0]),
        ] {
            let n_bands = sections.iter().sum::<u32>().max(6) as usize;
            let bands = streams(mode, sections, n_bands);
            let ff = text_band_divisors(mode, sections, n_bands).unwrap_or(vec![1.0; n_bands]);
            for p in [0usize, 1, 5, 97] {
                let x: Vec<f32> = (0..2 * n_bands).map(|i| (i as f32 * 0.37).sin()).collect();
                let (mut token, mut row) = (x.clone(), x);
                apply_rope_with_freq_factors(&mut token, p, 100.0, &ff);
                apply_mrope(&mut row, [p, p, p, 0], &bands, 100.0, Some(&ff));
                assert_eq!(
                    token.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    row.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{mode:?} {sections:?} at {p}"
                );
            }
        }
    }

    /// The embedding-row rule rides the reader's row: a Qwen-VL text
    /// tower decodes rows, Qwen3-VL's as wide as its deepstack, Qwen4 does
    /// with no deepstack, and every other reader refuses them.
    #[test]
    fn only_the_qwen_vl_towers_and_qwen4_take_embedding_rows() {
        let file = |arch: &str| {
            StubSource::with_tensors(&[])
                .with_key(
                    &format!("{arch}.rope.dimension_sections"),
                    arr(&[2, 2, 2, 0]),
                )
                .with_key(&format!("{arch}.n_deepstack_layers"), GgufValue::U32(2))
        };
        let rows = |arch: &str| {
            read_rotation(&file(arch), arch, 12, 12)
                .unwrap()
                .expect("M-RoPE")
                .embedding_rows
        };
        for arch in ["qwen2vl", "qwen4exp"] {
            assert_eq!(
                rows(arch),
                Some(EmbeddingRows {
                    n_deepstack_layers: 0
                })
            );
        }
        for arch in ["qwen3vl", "qwen3vlmoe"] {
            assert_eq!(
                rows(arch),
                Some(EmbeddingRows {
                    n_deepstack_layers: 2
                })
            );
        }
        assert_eq!(rows("qwen35"), None);
        assert_eq!(rows("glm4moe"), None);
    }

    /// `rope.section_order` loads only as upstream's default; `zyxt` is
    /// the order frink does not build, anything else upstream's throw.
    #[test]
    fn a_section_order_other_than_tyxz_is_refused() {
        let file =
            |v: GgufValue| StubSource::with_tensors(&[]).with_key("qwen2vl.rope.section_order", v);
        let absent = StubSource::with_tensors(&[]);
        assert_eq!(section_order_refusal(&absent, "qwen2vl"), None);
        assert_eq!(
            section_order_refusal(&file(GgufValue::String("tyxz".into())), "qwen2vl"),
            None
        );
        for (v, want) in [
            (GgufValue::String("zyxt".into()), "frink builds only"),
            (GgufValue::String("xyzt".into()), "unknown rope section"),
            (GgufValue::U32(1), "not a string"),
        ] {
            let got = section_order_refusal(&file(v), "qwen2vl");
            assert!(
                got.as_deref().is_some_and(|r| r.contains(want)),
                "{got:?} should name {want:?}"
            );
        }
    }
}
