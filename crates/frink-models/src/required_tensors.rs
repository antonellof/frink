//! Tensors a graph's `load_arch_tensors` creates REQUIRED (flag `0`)
//! that the generic loader treats as optional, and the one graph whose
//! embedding falls back to its lm head (#667).
//!
//! The generic decoder ties `output.weight` to `token_embd.weight` when
//! the file has no head, and loads the per-head Q/K norm weights when
//! present. Both are right for the graphs that create those tensors
//! `TENSOR_NOT_REQUIRED`, and wrong for a graph that creates them
//! REQUIRED: libllama refuses a file without one
//! (`check_tensor_dims: tensor '...' not found`, measured on each
//! fixture below), and frink used to serve it, tied or unnormed.
//!
//! * `apertus`: `apertus.cpp:24` creates `output.weight`, `:49`
//!   `attn_q_norm.weight` and `:51` `attn_k_norm.weight`, all flag `0`
//!   (`apertus_nooutput_tiny`, `apertus_noqnorm_tiny`,
//!   `apertus_noknorm_tiny`).
//! * `codeshell`: `codeshell.cpp:25` creates `output.weight` flag `0`
//!   (`codeshell_nooutput_tiny`). Its embedding runs the OTHER way:
//!   `:15-20` create `token_embd.weight` `TENSOR_NOT_REQUIRED` and,
//!   when it is absent, create the embedding from `output.weight`
//!   (`TENSOR_DUPLICATED`). That file is one libllama loads
//!   (`codeshell_notokenembd_tiny`, a golden), so frink loads it too,
//!   through [`embedding_from_output`]; no other graph at the pin has
//!   that fallback (`grep -n "tok_embd == NULL" src/models/*.cpp` is
//!   `codeshell.cpp:18` alone among served graphs).
//!
//! These are legacy rows read through `ArchFacts`
//! (`HparamRules::load_checks`, `TensorFacts::embedding_from_output`);
//! a `models/<arch>.rs` states its own.

use frink_gguf::TensorSource;

/// A REQUIRED tensor: `blk.{il}.` + the suffix on every trunk layer when
/// `per_layer`, else the model-level name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Required {
    pub name: &'static str,
    pub per_layer: bool,
    /// The llama.cpp line that creates it with flag `0`.
    pub line: &'static str,
}

const fn model(name: &'static str, line: &'static str) -> Required {
    Required {
        name,
        per_layer: false,
        line,
    }
}

const fn layer(name: &'static str, line: &'static str) -> Required {
    Required {
        name,
        per_layer: true,
        line,
    }
}

/// The legacy rows (module doc).
pub const REQUIRED_TENSORS: &[(&str, &[Required])] = &[
    (
        "apertus",
        &[
            model("output.weight", "apertus.cpp:24"),
            layer("attn_q_norm.weight", "apertus.cpp:49"),
            layer("attn_k_norm.weight", "apertus.cpp:51"),
        ],
    ),
    ("codeshell", &[model("output.weight", "codeshell.cpp:25")]),
];

/// The legacy rows' graphs whose `token_embd.weight` is created from
/// `output.weight` when absent, with the lines.
pub const EMBEDDING_FROM_OUTPUT: &[(&str, &str)] = &[("codeshell", "codeshell.cpp:15-20")];

/// The first REQUIRED tensor in `required` that `file` lacks, as a
/// refusal. `None` loads.
pub fn missing_required(
    file: &dyn TensorSource,
    arch: &str,
    n_layers: usize,
    required: &[Required],
) -> Option<String> {
    for r in required {
        let missing = if r.per_layer {
            (0..n_layers)
                .map(|il| format!("blk.{il}.{}", r.name))
                .find(|n| file.find_tensor(n).is_none())
        } else {
            Some(r.name.to_string()).filter(|n| file.find_tensor(n).is_none())
        };
        if let Some(name) = missing {
            return Some(format!(
                "{name} is absent; {} creates it REQUIRED for `{arch}`, so libllama refuses \
                 the file rather than run without it",
                r.line
            ));
        }
    }
    None
}

/// [`crate::models::HparamRules::load_checks`] for the legacy rows.
pub fn load_checks_from_table(
    file: &dyn TensorSource,
    arch: &str,
    n_layers: usize,
) -> Option<String> {
    let required = REQUIRED_TENSORS
        .iter()
        .find(|(a, _)| *a == arch)
        .map_or(&[][..], |(_, r)| *r);
    missing_required(file, arch, n_layers, required)
}

/// The legacy table's `TensorFacts::embedding_from_output` for `arch`.
pub fn embedding_from_output_from_table(arch: &str) -> Option<&'static str> {
    EMBEDDING_FROM_OUTPUT
        .iter()
        .find(|(a, _)| *a == arch)
        .map(|(_, l)| *l)
}

/// The llama.cpp lines where `arch` creates its embedding from
/// `output.weight` when the file has none, as the loaders read it.
pub fn embedding_from_output(arch: &str) -> Option<&'static str> {
    crate::models::ArchFacts::of(arch)
        .tensors
        .embedding_from_output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;

    const N_LAYERS: usize = 2;

    fn apertus_without(drop: &str) -> StubSource {
        let mut names = vec!["token_embd.weight", "output.weight"];
        let layered = [
            "blk.0.attn_q_norm.weight",
            "blk.0.attn_k_norm.weight",
            "blk.1.attn_q_norm.weight",
            "blk.1.attn_k_norm.weight",
        ];
        names.extend(layered);
        names.retain(|n| *n != drop);
        StubSource::with_tensors(&names)
    }

    fn refusal(file: &StubSource, arch: &str) -> Option<String> {
        crate::models::ArchFacts::of(arch)
            .rules
            .refusal(file, arch, N_LAYERS)
    }

    /// A complete apertus file loads; the next three tests each drop one
    /// REQUIRED tensor, which frink used to serve without.
    #[test]
    fn a_complete_apertus_file_passes() {
        assert_eq!(refusal(&apertus_without("none"), "apertus"), None);
    }

    /// `apertus.cpp:24`: frink tied the head to the embedding instead.
    #[test]
    fn apertus_without_output_weight_is_refused_by_name() {
        let why = refusal(&apertus_without("output.weight"), "apertus").expect("refused");
        assert!(
            why.starts_with("output.weight is absent; apertus.cpp:24"),
            "{why}"
        );
    }

    /// `apertus.cpp:49`, on a layer past the first too: frink skipped
    /// the Q norm.
    #[test]
    fn apertus_without_attn_q_norm_is_refused_by_name() {
        let why =
            refusal(&apertus_without("blk.1.attn_q_norm.weight"), "apertus").expect("refused");
        assert!(
            why.starts_with("blk.1.attn_q_norm.weight is absent; apertus.cpp:49"),
            "{why}"
        );
    }

    /// `apertus.cpp:51`: frink skipped the K norm.
    #[test]
    fn apertus_without_attn_k_norm_is_refused_by_name() {
        let why =
            refusal(&apertus_without("blk.0.attn_k_norm.weight"), "apertus").expect("refused");
        assert!(
            why.starts_with("blk.0.attn_k_norm.weight is absent; apertus.cpp:51"),
            "{why}"
        );
    }

    /// `codeshell.cpp:25`: the head is REQUIRED, and an embedding alone
    /// does not stand in for it. The reverse is the graph's own
    /// fallback (`:15-20`) and loads.
    #[test]
    fn codeshell_without_output_weight_is_refused_and_without_token_embd_loads() {
        let no_head = StubSource::with_tensors(&["token_embd.weight"]);
        let why = refusal(&no_head, "codeshell").expect("refused");
        assert!(
            why.starts_with("output.weight is absent; codeshell.cpp:25"),
            "{why}"
        );
        let no_embd = StubSource::with_tensors(&["output.weight"]);
        assert_eq!(refusal(&no_embd, "codeshell"), None);
        assert_eq!(
            embedding_from_output("codeshell"),
            Some("codeshell.cpp:15-20")
        );
    }

    /// The rows answer for their graphs and nobody else's: `llama`
    /// creates its head `TENSOR_NOT_REQUIRED` and ties, and has no
    /// reverse fallback.
    #[test]
    fn only_the_tabled_graphs_require_or_fall_back() {
        let empty = StubSource::with_tensors(&[]);
        for arch in ["llama", "starcoder2", "jais2", "pangu-embedded"] {
            assert_eq!(refusal(&empty, arch), None, "{arch}");
            assert_eq!(embedding_from_output(arch), None, "{arch}");
        }
        assert_eq!(embedding_from_output("apertus"), None);
    }
}
