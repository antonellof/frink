//! Whether an architecture's graph applies the RoPE factor tensors
//! (`rope_freqs.weight`, LongRoPE's `rope_factors_long.weight` /
//! `rope_factors_short.weight`), ignores them, or never creates them,
//! and which of the three its tensor loader creates.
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
//! # Which tensors a creating graph creates
//!
//! A graph that creates factor tensors does not create all three
//! (#669). [`FactorTensors`] is the rule, one of three:
//!
//! * [`FactorTensors::ByScalingType`]: `if (hparams.rope_scaling_type_train
//!   == LLAMA_ROPE_SCALING_TYPE_LONGROPE)` the LongRoPE pair, else
//!   `rope_freqs` (`llama.cpp:61-67`). `rope_scaling_type_train` is
//!   `{arch}.rope.scaling.type`, `"linear"` when the key is absent
//!   (`llama-model.cpp:1499-1502`), compared exactly
//!   (`llama_rope_scaling_type_from_string`, `:1090-1098`).
//! * [`FactorTensors::Freqs`]: `rope_freqs` whatever the key says
//!   (`arcee.cpp:37`).
//! * [`FactorTensors::LongRopePair`]: the pair whatever the key says
//!   (`phi3.cpp:54-55`).
//!
//! Every other factor tensor is one the loader did not create, so a file
//! carrying it fails libllama's tensor count the way a NotCreated graph's
//! does, and frink refuses it by name ([`uncreated_factor_refusal`]).
//! Measured on `mistral3_longrope_pair_tiny`,
//! `mistral3_longrope_freqs_tiny`, `exaone_longrope_pair_tiny` and
//! `phimoe_rope_freqs_tiny`, one per branch.
//!
//! # The audit (llama.cpp `604cc430`, every `src/models/*.cpp`)
//!
//! `grep -l "ROPE_FREQS\|ROPE_FACTORS" src/models/*.cpp` lists the 29
//! tensor loaders that create the tensors; no common path in
//! `llama-model.cpp` creates them. For each, the graph it builds
//! (`models.h` `using graph = ...` where it borrows another's):
//!
//! | graph | creates | which | `ggml_rope_ext` factors | frink |
//! |---|---|---|---|---|
//! | `apertus` | `:30-36` | by scaling type | `get_rope_factors` `:87,99,102` | applied |
//! | `arcee` | `:37` | `rope_freqs` | `get_rope_factors` `:80,87,93` | applied |
//! | `deci` | `:55-61` | by scaling type | `get_rope_factors` `:122,128,131` | applied |
//! | `exaone` | `:35` | `rope_freqs` | `get_rope_factors` `:75,81,84` | applied |
//! | `exaone4` | `:52` | `rope_freqs` | `get_rope_factors` `:117,128,131` | applied |
//! | `exaone-moe` | `:58` | `rope_freqs` | `get_rope_factors` `:139,151,154` | applied |
//! | `granite` | `:86-92` | by scaling type | `get_rope_factors` `:217-225` | applied |
//! | `granite-moe` | `:48-54` | by scaling type | `granite`'s graph | applied |
//! | `granite-swa` | `:86-92` | by scaling type | `get_rope_factors` `:213-221` | applied |
//! | `granite-hybrid` | `:106,120` | `rope_freqs` | `get_rope_factors` `:211-215` | applied |
//! | `llama` | `:61-67` | by scaling type | `get_rope_factors` `:140-153` | applied |
//! | `llama4` | `:73` | `rope_freqs` | `get_rope_factors` `:155-169` | applied |
//! | `lfm3` | `:80` | `rope_freqs` | full layers only, `:113` | applied |
//! | `minicpm` | `:53-59` | by scaling type | `granite`'s graph | applied |
//! | `mistral3` | `:65-71` | by scaling type | `get_rope_factors` `:179-192` | applied |
//! | `nanbeige` | `:57` | `rope_freqs` | `get_rope_factors` `:113-124` | applied |
//! | `phi3` | `:54-55` | LongRoPE pair | `get_rope_factors` `:97-114` | applied |
//! | `phimoe` | `:43-44` | LongRoPE pair | `phi3`'s graph | applied |
//! | `step35` | `:72-77,124-129` | by scaling type | full layers only, `:236,445` | applied |
//! | `pangu-embedded` | `:41-46` | by scaling type | `nullptr` `:91-100` | **unread** |
//! | `falcon-h1` | `:97` | `rope_freqs` | `nullptr` `:142-145` | **unread** |
//! | `refact` | `:42-48` | by scaling type | no RoPE (ALiBi) | **unread** |
//! | `llada` | `:46` | | `nullptr` `:99-102` | not served |
//! | `cogvlm` | `:36` | | `ggml_rope`, no factors `:116-117` | not served |
//! | `minicpm3` | `:54-55` | | `get_rope_factors` `:94,165-175` | MLA, not here |
//! | `gemma4`, `gemma4-assistant` | `:96`, `:68` | | full layers only | own loader |
//! | `eagle3`, `dflash` | `:99`, `:324` | | `get_rope_factors`, layer 0's | draft heads |
//!
//! Every other graph is NotCreated, including the eight that call
//! `get_rope_factors` without creating anything for it to return
//! (`bailingmoe`, `cohere2`, `cohere2moe`, `deepseek`, `granite-switch`,
//! `hunyuan-moe`, `hunyuan-vl`, `hy-v3`).
//!
//! Default-deny holds every audited architecture to llama.cpp: a real
//! checkpoint cannot carry a factor tensor its graph does not create
//! (libllama would not load it), so the only files whose answer changes
//! are ones libllama refuses too.
//!
//! What this does NOT model: `lfm3.cpp:79-82` creates `rope_freqs` on
//! full-attention layers only, so a file with none would create nothing;
//! no `lfm3` checkpoint has no full-attention layer, and frink applies
//! the factors on none of its layers then anyway (`lfm3.cpp:113`).

use frink_gguf::TensorSource;

/// Which factor tensors a creating graph's tensor loader creates
/// (module doc).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FactorTensors {
    /// `rope_freqs.weight` only.
    Freqs,
    /// `rope_factors_long.weight` and `rope_factors_short.weight` only.
    LongRopePair,
    /// The pair when `{arch}.rope.scaling.type` is `longrope`, else
    /// `rope_freqs.weight`.
    ByScalingType,
}

/// `rope_freqs.weight`, Llama 3's per-band correction.
pub const FREQS: &[&str] = &["rope_freqs.weight"];
/// LongRoPE's pair, picked by context (`get_rope_factors`).
pub const LONGROPE_PAIR: &[&str] = &["rope_factors_long.weight", "rope_factors_short.weight"];

/// llama.cpp's spelling of `LLAMA_ROPE_SCALING_TYPE_LONGROPE`
/// (`llama-model.cpp:1083`).
const LONGROPE: &str = "longrope";

impl FactorTensors {
    /// The tensors the loader creates for a file whose
    /// `{arch}.rope.scaling.type` is `scaling_type` (`None`: absent,
    /// which llama.cpp reads as `"linear"`).
    pub fn created(self, scaling_type: Option<&str>) -> &'static [&'static str] {
        match self {
            Self::Freqs => FREQS,
            Self::LongRopePair => LONGROPE_PAIR,
            Self::ByScalingType if scaling_type == Some(LONGROPE) => LONGROPE_PAIR,
            Self::ByScalingType => FREQS,
        }
    }

    /// The condition, for a refusal.
    fn describe(self, scaling_type: Option<&str>) -> String {
        match self {
            Self::Freqs => "creates only rope_freqs.weight".to_string(),
            Self::LongRopePair => {
                "creates only rope_factors_long.weight and rope_factors_short.weight".to_string()
            }
            Self::ByScalingType => format!(
                "creates only {} when rope.scaling.type is {:?} (LongRoPE's pair only for \
                 \"longrope\")",
                self.created(scaling_type).join(" and "),
                scaling_type.unwrap_or("linear"),
            ),
        }
    }
}

/// What an architecture's graph does with the RoPE factor tensors
/// (module doc). Each non-default variant carries which tensors the
/// loader creates and the llama.cpp lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeFactors {
    /// The tensor loader creates none of them; a file carrying one is
    /// refused, as libllama refuses it.
    NotCreated,
    /// Created and passed to `ggml_rope_ext`.
    Applied(FactorTensors, &'static str),
    /// Created and never passed: loaded, shape-checked, and ignored.
    Unread(FactorTensors, &'static str),
}

impl RopeFactors {
    /// The tensors the loader creates for a file whose
    /// `{arch}.rope.scaling.type` is `scaling_type`.
    pub fn created(self, scaling_type: Option<&str>) -> &'static [&'static str] {
        match self {
            Self::NotCreated => &[],
            Self::Applied(which, _) | Self::Unread(which, _) => which.created(scaling_type),
        }
    }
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
        RopeFactors::Applied(FactorTensors::ByScalingType, "apertus.cpp:30-36,87,99,102"),
    ),
    (
        "arcee",
        RopeFactors::Applied(FactorTensors::Freqs, "arcee.cpp:37,80,87,93"),
    ),
    (
        "deci",
        RopeFactors::Applied(FactorTensors::ByScalingType, "deci.cpp:55-61,122,128,131"),
    ),
    (
        "exaone",
        RopeFactors::Applied(FactorTensors::Freqs, "exaone.cpp:35,75,81,84"),
    ),
    (
        "granitehybrid",
        RopeFactors::Applied(FactorTensors::Freqs, "granite-hybrid.cpp:106,120,211-215"),
    ),
    (
        "granite-hybrid",
        RopeFactors::Applied(FactorTensors::Freqs, "granite-hybrid.cpp:106,120,211-215"),
    ),
    (
        "minicpm",
        RopeFactors::Applied(
            FactorTensors::ByScalingType,
            "minicpm.cpp:53-59; granite.cpp:217-225",
        ),
    ),
    (
        "mistral3",
        RopeFactors::Applied(FactorTensors::ByScalingType, "mistral3.cpp:65-71,179-192"),
    ),
    (
        "nanbeige",
        RopeFactors::Applied(FactorTensors::Freqs, "nanbeige.cpp:57,113-124"),
    ),
    (
        "phi3",
        RopeFactors::Applied(FactorTensors::LongRopePair, "phi3.cpp:54-55,97-114"),
    ),
    (
        "pangu-embedded",
        RopeFactors::Unread(
            FactorTensors::ByScalingType,
            "pangu-embed.cpp:41-46 create, :91-100 pass nullptr",
        ),
    ),
    (
        "falcon-h1",
        RopeFactors::Unread(
            FactorTensors::Freqs,
            "falcon-h1.cpp:97 creates, :142-145 pass nullptr",
        ),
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
/// graph's tensor loader does not create for it. `scaling_type` is the
/// file's `{arch}.rope.scaling.type`. `None` loads.
pub fn uncreated_factor_refusal(
    file: &dyn TensorSource,
    arch: &str,
    rule: RopeFactors,
    scaling_type: Option<&str>,
) -> Option<String> {
    let created = rule.created(scaling_type);
    let name = ROPE_FACTOR_TENSORS
        .iter()
        .find(|n| !created.contains(n) && file.find_tensor(n).is_some())?;
    let what = match rule {
        RopeFactors::NotCreated => "never creates it".to_string(),
        RopeFactors::Applied(which, _) | RopeFactors::Unread(which, _) => {
            which.describe(scaling_type)
        }
    };
    Some(format!(
        "{name} is present, but llama.cpp's `{arch}` tensor loader {what}, so libllama \
         refuses the file (llama-model-loader.cpp:1406-1408, wrong number of tensors) rather \
         than rotate by it"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The audit, pinned: every served architecture whose graph applies
    /// or ignores the tensors, which ones its loader creates, and nobody
    /// else. A row that drifts (a registry file that forgets its fact, a
    /// legacy row left behind, a `LongRopePair` graph stated as
    /// `ByScalingType`) turns this red.
    #[test]
    fn the_audit_is_what_the_facts_state() {
        use FactorTensors::{ByScalingType as Scaling, Freqs, LongRopePair as Pair};
        let applied = [
            ("apertus", Scaling),
            ("arcee", Freqs),
            ("deci", Scaling),
            ("exaone", Freqs),
            ("exaone4", Freqs),
            ("exaone-moe", Freqs),
            ("granite", Scaling),
            ("granitemoe", Scaling),
            ("granite-moe", Scaling),
            ("granite_swa", Scaling),
            ("granitehybrid", Freqs),
            ("granite-hybrid", Freqs),
            ("llama", Scaling),
            ("llama4", Freqs),
            ("lfm3", Freqs),
            ("minicpm", Scaling),
            ("mistral3", Scaling),
            ("nanbeige", Freqs),
            ("phi3", Pair),
            ("phimoe", Pair),
            ("step35", Scaling),
        ];
        let unread = [
            ("pangu-embedded", Scaling),
            ("falcon-h1", Freqs),
            ("refact", Scaling),
        ];
        let find = |list: &[(&str, FactorTensors)], name: &str| {
            list.iter().find(|(a, _)| *a == name).map(|(_, w)| *w)
        };
        for p in crate::capability::architecture_catalog() {
            let name = p.gguf_name;
            let got = rope_factors(name);
            if let Some(want) = find(&applied, name) {
                assert!(
                    matches!(got, RopeFactors::Applied(w, _) if w == want),
                    "{name}: {got:?}"
                );
            } else if let Some(want) = find(&unread, name) {
                assert!(
                    matches!(got, RopeFactors::Unread(w, _) if w == want),
                    "{name}: {got:?}"
                );
            } else {
                assert_eq!(got, RopeFactors::NotCreated, "{name}");
            }
        }
        for (name, _) in applied.iter().chain(&unread) {
            assert!(
                crate::capability::resolve_profile(name).is_some(),
                "{name} is not a catalog name"
            );
        }
    }

    /// The two kinds partition the three names the config reads, so a
    /// fourth factor tensor cannot be read without a rule for it.
    #[test]
    fn freqs_and_the_pair_are_the_tensors_the_config_reads() {
        let mut kinds: Vec<&str> = FREQS.iter().chain(LONGROPE_PAIR).copied().collect();
        let mut read = ROPE_FACTOR_TENSORS.to_vec();
        kinds.sort_unstable();
        read.sort_unstable();
        assert_eq!(kinds, read);
    }

    /// Each tensor is refused by name on a graph that never creates it,
    /// and on no other.
    #[test]
    fn a_factor_tensor_the_graph_never_creates_is_refused_by_name() {
        for name in ROPE_FACTOR_TENSORS {
            let file = crate::test_source::StubSource::with_tensors(&[name]);
            let why = uncreated_factor_refusal(&file, "cohere2", rope_factors("cohere2"), None)
                .expect("cohere2 creates no factor tensor");
            assert!(why.contains(name), "{why}");
            assert!(why.contains("never creates it"), "{why}");
        }
        let empty = crate::test_source::StubSource::with_tensors(&[]);
        assert_eq!(
            uncreated_factor_refusal(&empty, "cohere2", RopeFactors::NotCreated, None),
            None
        );
    }

    /// #669: a creating graph creates one kind, chosen per graph or by
    /// `rope.scaling.type`. Every (rule, scaling type, tensor) cell: the
    /// tensor loads exactly where the loader creates it, and is refused
    /// by name everywhere else. `llama` and `pangu-embedded` choose by
    /// the key, `arcee` and `falcon-h1` always create `rope_freqs`,
    /// `phi3` always the pair. Absent and `"linear"`/`"yarn"` mean
    /// `rope_freqs`; only the exact `"longrope"` means the pair.
    #[test]
    fn only_the_factor_tensors_the_loader_creates_load() {
        let cases: [(&str, Option<&str>, &[&str]); 9] = [
            ("llama", None, FREQS),
            ("llama", Some("linear"), FREQS),
            ("llama", Some("yarn"), FREQS),
            ("llama", Some("LongRoPE"), FREQS),
            ("llama", Some("longrope"), LONGROPE_PAIR),
            ("pangu-embedded", Some("longrope"), LONGROPE_PAIR),
            ("arcee", Some("longrope"), FREQS),
            ("falcon-h1", None, FREQS),
            ("phi3", None, LONGROPE_PAIR),
        ];
        for (arch, scaling, created) in cases {
            let rule = rope_factors(arch);
            assert_eq!(rule.created(scaling), created, "{arch} {scaling:?}");
            for name in ROPE_FACTOR_TENSORS {
                let file = crate::test_source::StubSource::with_tensors(&[name]);
                let got = uncreated_factor_refusal(&file, arch, rule, scaling);
                if created.contains(name) {
                    assert_eq!(got, None, "{arch} {scaling:?} {name}");
                } else {
                    let why = got.unwrap_or_else(|| panic!("{arch} {scaling:?} {name} loaded"));
                    assert!(why.starts_with(&format!("{name} is present")), "{why}");
                    assert!(why.contains("creates only"), "{why}");
                }
            }
        }
    }
}
