//! `gptneox` (GPT-NeoX, Pythia): `src/models/gptneox.cpp` at the pinned
//! commit.
//!
//! - **A LayerNorm with weight and bias** at every site.
//! - **A parallel residual when the file says so** (`:5` reads
//!   `use_parallel_residual`, `:143-166`): two norms, attention over
//!   `attn_norm(x)` and the FFN over `ffn_norm(x)`
//!   ([`crate::parallel_residual::GPTNEOX`]).
//! - **REQUIRED biases** on the fused `attn_qkv` (`:66-67`), on
//!   `attn_output` and on the dense FFN's up and down (no gate: the FFN
//!   is the ungated GELU).
//! - **The exact GELU, but the tanh one for GPT-NeoX-20B** (`:48-54`), or
//!   what `hidden_activation` names ([`ffn_activation`]).
//!
//! Evidence: `tests/parallel_residual_graphs.rs`, against libllama.
//!
//! # Evidence notes: `gptneox`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/parallel_residual_graphs.rs: the PARALLEL residual
//! (`crate::parallel_residual`). `gptneox` (Pythia, GPT-NeoX-20B):
//! `x + attn(ln1(x)) + ffn(ln2(x))` under `use_parallel_residual`
//! (`gptneox.cpp:5,143-166`) and the sequential form under `false`
//! (`:167-195`), both matched; the biased LayerNorm, a fused
//! `attn_qkv` with its bias, REQUIRED `attn_output.bias` and FFN
//! biases (`crate::proj_bias`), the ungated GELU FFN, a partial NEOX
//! rotary, no `head_count_kv` in the file. `plamo` (PLaMo-13B): a
//! Llama whose FFN reads the vector attention read (`plamo.cpp:
//! 64,97-98,111-112`), one RMSNorm per layer, GQA 8:1, NEOX.

use super::facts::{ArchFacts, FfnFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::config::FfnActivation;
use crate::norm::NormFunction;
use crate::norm_sites::NormSites;
use crate::proj_bias::Presence;
use crate::qkv_fused::QkvTensors;

/// `gptneox.cpp:48-54` and `llm_ffn_op_type_from_string` with no forced
/// gate (`llama-model.cpp:1333-1365`). GPT-NeoX-20B is the file of 44
/// layers and an FFN 24576 wide; a name upstream does not know leaves the
/// default. The ungated SiLU and ReLU and the gated names have no
/// published file and are refused.
pub fn ffn_activation(
    hidden_activation: Option<&str>,
    n_layers: usize,
    n_ff: Option<usize>,
) -> Result<FfnActivation, String> {
    let default = if n_layers == 44 && n_ff == Some(24576) {
        FfnActivation::GeluUngated
    } else {
        FfnActivation::GeluErfUngated
    };
    match hidden_activation {
        None => Ok(default),
        Some("gelu" | "gelu_python") => Ok(FfnActivation::GeluErfUngated),
        Some(
            "gelu_pytorch_tanh" | "gelu_new" | "gelu_fast" | "gelu_accurate" | "gelu_python_tanh",
        ) => Ok(FfnActivation::GeluUngated),
        Some(name @ ("geglu" | "silu" | "swish" | "swiglu" | "relu" | "reglu")) => Err(format!(
            "`{name}` in a GPT-NeoX FFN, which has no gate, is not implemented"
        )),
        Some(_) => Ok(default),
    }
}

pub const FACTS: ArchFacts = ArchFacts {
    ffn: FfnFacts {
        gelu_ungated: true,
        gelu_ungated_by_file: true,
        ..ArchFacts::DEFAULT.ffn
    },
    topology: TopologyFacts {
        parallel_residual: Some(&crate::parallel_residual::GPTNEOX),
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        // `output.weight` flag `0`: a file without it is refused (#670).
        output_head: crate::required_tensors::OutputHead::Required("gptneox.cpp:58"),
        norm_sites: NormSites {
            function: NormFunction::LayerNormBias,
            ..NormSites::GENERIC
        },
        attn_out_bias: Some(Presence::Required),
        ffn_bias: Some((Presence::Required, false)),
        qkv_tensors: QkvTensors::Fused(Some(Presence::Required)),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["gptneox"],
    source: "src/models/gptneox.cpp",
    // The parallel residual's two arms, each on a real graph
    // (`crate::parallel_residual`, tests/parallel_residual_graphs.rs):
    // `gptneox` (Pythia, GPT-NeoX-20B) under `use_parallel_residual`
    // with two norms, `plamo` (PLaMo-13B) with the one shared norm.
    // NEOX RoPE: llama-model.cpp:2651 (gptneox), :2639 (plamo).
    profile: ArchProfile::gqa_neox("gptneox"),
    facts: FACTS,
    evidence: Some("tests/parallel_residual_graphs.rs: a fixture against libllama's logits"),
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Sabotage: take the 20B test off the default.
    #[test]
    fn the_gelu_is_exact_but_for_the_20b_and_what_the_file_names() {
        let act = |name, layers, ff| ffn_activation(name, layers, Some(ff));
        let (exact, tanh) = (FfnActivation::GeluErfUngated, FfnActivation::GeluUngated);
        assert_eq!(act(None, 6, 512), Ok(exact.clone()), "Pythia 14M");
        assert_eq!(act(None, 44, 24576), Ok(tanh.clone()), "GPT-NeoX-20B");
        assert_eq!(act(None, 44, 512), Ok(exact.clone()));
        assert_eq!(act(Some("gelu"), 44, 24576), Ok(exact));
        assert_eq!(act(Some("gelu_fast"), 6, 512), Ok(tanh.clone()));
        assert_eq!(act(Some("quick_gelu"), 44, 24576), Ok(tanh));
        assert!(act(Some("silu"), 6, 512).is_err());
    }
}
