//! Whether an architecture's graph applies the RoPE factor tensors
//! (`rope_freqs.weight`, LongRoPE's `rope_factors_long.weight` /
//! `rope_factors_short.weight`), ignores them, or never creates them.
//!
//! The three are model-level tensors `ModelConfig::from_gguf` used to
//! read for EVERY architecture and fold into the rotation. llama.cpp
//! does no such thing. Each graph's own `load_arch_tensors` decides
//! whether the tensors exist at all, and its graph decides whether
//! `ggml_rope_ext` receives them (#667). There are three answers, and
//! [`RopeFactors`] is one per architecture:
//!
//! * **Applied**: the tensor loader creates them (`TENSOR_NOT_REQUIRED`)
//!   and the graph passes `model.get_rope_factors(cparams, il)` (or the
//!   layer's `rope_freqs`) as `ggml_rope_ext`'s factors argument.
//! * **Unread**: the tensor loader creates them, so a file carrying one
//!   loads, and the graph passes `nullptr`. libllama's logits are the
//!   same with and without them (measured on `pangu_embedded_rope_tiny`
//!   and `falcon_h1_rope_tiny`), so frink leaves them unread
//!   (`crate::unread_tensors`) instead of rotating by them.
//! * **NotCreated**, the default: the tensor loader never creates
//!   them. `get_rope_factors` then returns `nullptr` even where the
//!   graph calls it (`cohere2.cpp:83`, `deepseek.cpp:106`, ...), and a
//!   file carrying one fails libllama's tensor count
//!   (`llama-model-loader.cpp:1406-1408`, "wrong number of tensors",
//!   measured on `cohere2_rope_tiny`). frink refuses the file by name.
//!
//! # The audit (llama.cpp `604cc430`, every `src/models/*.cpp`)
//!
//! `grep -l "ROPE_FREQS\|ROPE_FACTORS" src/models/*.cpp` lists the 29
//! tensor loaders that create the tensors; no common path in
//! `llama-model.cpp` creates them. For each, the graph it builds
//! (`models.h` `using graph = ...` where it borrows another's):
//!
//! | graph | creates | `ggml_rope_ext` factors | frink |
//! |---|---|---|---|
//! | `apertus` | `:30-36` | `get_rope_factors` `:87,99,102` | applied |
//! | `arcee` | `:37` | `get_rope_factors` `:80,87,93` | applied |
//! | `deci` | `:55-61` | `get_rope_factors` `:122,128,131` | applied |
//! | `exaone` | `:35` | `get_rope_factors` `:75,81,84` | applied |
//! | `exaone4` | `:52` | `get_rope_factors` `:117,128,131` | applied |
//! | `exaone-moe` | `:58` | `get_rope_factors` `:139,151,154` | applied |
//! | `granite` | `:86-92` | `get_rope_factors` `:217-225` | applied |
//! | `granite-moe` | `:48-54` | `granite`'s graph | applied |
//! | `granite-swa` | `:86-92` | `get_rope_factors` `:213-221` | applied |
//! | `granite-hybrid` | `:106,120` | `get_rope_factors` `:211-215` | applied |
//! | `llama` | `:61-67` | `get_rope_factors` `:140-153` | applied |
//! | `llama4` | `:73` | `get_rope_factors` `:155-169` | applied |
//! | `lfm3` | `:80` | full layers only, `:113` | applied |
//! | `minicpm` | `:53-59` | `granite`'s graph | applied |
//! | `mistral3` | `:65-71` | `get_rope_factors` `:179-192` | applied |
//! | `nanbeige` | `:57` | `get_rope_factors` `:113-124` | applied |
//! | `phi3` | `:54-55` | `get_rope_factors` `:97-114` | applied |
//! | `phimoe` | `:43-44` | `phi3`'s graph | applied |
//! | `step35` | `:73-76,125-128` | full layers only, `:236,445` | applied |
//! | `pangu-embedded` | `:41-46` | `nullptr` `:91-100` | **unread** |
//! | `falcon-h1` | `:97` | `nullptr` `:142-145` | **unread** |
//! | `refact` | `:42-48` | no RoPE (ALiBi) | **unread** |
//! | `llada` | `:46` | `nullptr` `:99-102` | not served |
//! | `cogvlm` | `:36` | `ggml_rope`, no factors `:116-117` | not served |
//! | `minicpm3` | `:54-55` | `get_rope_factors` `:94,165-175` | MLA, not here |
//! | `gemma4`, `gemma4-assistant` | `:96`, `:68` | full layers only | own loader |
//! | `eagle3`, `dflash` | `:99`, `:324` | `get_rope_factors`, layer 0's | draft heads |
//!
//! Every other graph is NotCreated, including the eight that call
//! `get_rope_factors` without creating anything for it to return
//! (`bailingmoe`, `cohere2`, `cohere2moe`, `deepseek`, `granite-switch`,
//! `hunyuan-moe`, `hunyuan-vl`, `hy-v3`).
//!
//! Default-deny holds every audited architecture to llama.cpp: a real
//! checkpoint of a NotCreated graph cannot carry the tensors (libllama
//! would not load it), so the only files whose answer changes are ones
//! libllama refuses too.
//!
//! What this does NOT model: within an Applied graph, which of the
//! tensors it creates. Most create `rope_freqs` or the LongRoPE pair
//! depending on `rope.scaling.type` (`apertus.cpp:31`), some only one
//! kind (`phi3.cpp:54-55` the pair, `arcee.cpp:37` `rope_freqs`). frink
//! reads whichever the file has, `rope_freqs` first, as
//! `get_rope_factors` picks.

use frink_gguf::TensorSource;

/// What an architecture's graph does with the RoPE factor tensors
/// (module doc). Each non-default variant carries the llama.cpp lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeFactors {
    /// The tensor loader creates none of them; a file carrying one is
    /// refused, as libllama refuses it.
    NotCreated,
    /// Created and passed to `ggml_rope_ext`.
    Applied(&'static str),
    /// Created and never passed: loaded, shape-checked, and ignored.
    Unread(&'static str),
}

/// The three tensors, as `crate::config::MODEL_LEVEL_TENSORS_READ_BY_CONFIG`
/// names them.
pub const ROPE_FACTOR_TENSORS: &[&str] = crate::config::MODEL_LEVEL_TENSORS_READ_BY_CONFIG;

/// The legacy rows: every architecture not yet in `crate::models` whose
/// graph creates the tensors (module doc's table). Registry
/// architectures state theirs in their own file.
pub const ROPE_FACTOR_GRAPHS: &[(&str, RopeFactors)] = &[
    (
        "apertus",
        RopeFactors::Applied("apertus.cpp:30-36,87,99,102"),
    ),
    ("arcee", RopeFactors::Applied("arcee.cpp:37,80,87,93")),
    ("deci", RopeFactors::Applied("deci.cpp:55-61,122,128,131")),
    ("exaone", RopeFactors::Applied("exaone.cpp:35,75,81,84")),
    (
        "granitehybrid",
        RopeFactors::Applied("granite-hybrid.cpp:106,120,211-215"),
    ),
    (
        "granite-hybrid",
        RopeFactors::Applied("granite-hybrid.cpp:106,120,211-215"),
    ),
    (
        "minicpm",
        RopeFactors::Applied("minicpm.cpp:53-59; granite.cpp:217-225"),
    ),
    (
        "mistral3",
        RopeFactors::Applied("mistral3.cpp:65-71,179-192"),
    ),
    ("nanbeige", RopeFactors::Applied("nanbeige.cpp:57,113-124")),
    ("phi3", RopeFactors::Applied("phi3.cpp:54-55,97-114")),
    (
        "pangu-embedded",
        RopeFactors::Unread("pangu-embed.cpp:41-46 create, :91-100 pass nullptr"),
    ),
    (
        "falcon-h1",
        RopeFactors::Unread("falcon-h1.cpp:97 creates, :142-145 pass nullptr"),
    ),
];

/// The legacy table's answer for `arch` (`ArchFacts::from_tables`).
pub fn rope_factors_from_table(arch: &str) -> RopeFactors {
    ROPE_FACTOR_GRAPHS
        .iter()
        .find(|(a, _)| *a == arch)
        .map_or(RopeFactors::NotCreated, |(_, r)| *r)
}

/// What `arch`'s graph does with the tensors, as the loaders read it.
pub fn rope_factors(arch: &str) -> RopeFactors {
    crate::models::ArchFacts::of(arch).scaling.rope_factors
}

/// Why a file of `arch` cannot load: it carries a factor tensor the
/// graph never creates. `None` loads.
pub fn not_created_refusal(
    file: &dyn TensorSource,
    arch: &str,
    rule: RopeFactors,
) -> Option<String> {
    if rule != RopeFactors::NotCreated {
        return None;
    }
    let name = ROPE_FACTOR_TENSORS
        .iter()
        .find(|n| file.find_tensor(n).is_some())?;
    Some(format!(
        "{name} is present, but llama.cpp's `{arch}` tensor loader never creates it, so \
         libllama refuses the file (llama-model-loader.cpp:1406-1408, wrong number of \
         tensors) rather than rotate by it"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The audit, pinned: every served architecture whose graph applies
    /// or ignores the tensors, and nobody else. A row that drifts (a
    /// registry file that forgets its fact, a legacy row left behind)
    /// turns this red.
    #[test]
    fn the_audit_is_what_the_facts_state() {
        let applied = [
            "apertus",
            "arcee",
            "deci",
            "exaone",
            "exaone4",
            "exaone-moe",
            "granite",
            "granitemoe",
            "granite-moe",
            "granite_swa",
            "granitehybrid",
            "granite-hybrid",
            "llama",
            "llama4",
            "lfm3",
            "minicpm",
            "mistral3",
            "nanbeige",
            "phi3",
            "phimoe",
            "step35",
        ];
        let unread = ["pangu-embedded", "falcon-h1", "refact"];
        for p in crate::capability::architecture_catalog() {
            let name = p.gguf_name;
            let got = rope_factors(name);
            if applied.contains(&name) {
                assert!(matches!(got, RopeFactors::Applied(_)), "{name}: {got:?}");
            } else if unread.contains(&name) {
                assert!(matches!(got, RopeFactors::Unread(_)), "{name}: {got:?}");
            } else {
                assert_eq!(got, RopeFactors::NotCreated, "{name}");
            }
        }
        for name in applied.iter().chain(&unread) {
            assert!(
                crate::capability::resolve_profile(name).is_some(),
                "{name} is not a catalog name"
            );
        }
    }

    /// Each tensor is refused by name on a graph that never creates it,
    /// and on no other.
    #[test]
    fn a_factor_tensor_the_graph_never_creates_is_refused_by_name() {
        for name in ROPE_FACTOR_TENSORS {
            let file = crate::test_source::StubSource::with_tensors(&[name]);
            let why = not_created_refusal(&file, "cohere2", rope_factors("cohere2"))
                .expect("cohere2 creates no factor tensor");
            assert!(why.contains(name), "{why}");
            for arch in ["llama", "pangu-embedded"] {
                assert_eq!(
                    not_created_refusal(&file, arch, rope_factors(arch)),
                    None,
                    "{arch}"
                );
            }
        }
        let empty = crate::test_source::StubSource::with_tensors(&[]);
        assert_eq!(
            not_created_refusal(&empty, "cohere2", RopeFactors::NotCreated),
            None
        );
    }
}
