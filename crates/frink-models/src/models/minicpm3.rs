//! `minicpm3`: `src/models/minicpm3.cpp` at the pinned commit.
//!
//! MiniCPM3 is DeepSeek-2's latent attention under MiniCPM's multipliers,
//! on a dense SwiGLU model. It runs on the MLA engine
//! (`crate::mla_arch`, row [`MLA`]):
//!
//! - **Q is always low-rank** (`:5,35-38`): `attention.q_lora_rank`
//!   REQUIRED, with no lite rule. The converter leaves the key out when
//!   the checkpoint has none; upstream then throws, and so does this.
//! - **One combined `attn_kv_b`** (`:42`), the naive form
//!   (`crate::mla::MlaKvB::Combined`), with `attn_q_a_norm` and
//!   `attn_kv_a_norm` REQUIRED.
//! - **The multipliers are literals with no key** (`:65-67`): the
//!   embedding by 12, both branches by `1.4 / sqrt(n_layer)`, the normed
//!   stream by `256 / n_embd` before the head. The numbers `minicpm`
//!   seeds its keys with (`MultiplierDefaults::MiniCpm`), MULTIPLIED here
//!   at the third site where Granite's graph divides.
//! - **NEOX RoPE** on the trailing `rope.dimension_count` channels of
//!   each query head and on the one shared `k_pe`
//!   (`llama_model_rope_type`'s MINICPM3 row).
//! - **LongRoPE's factor pair**, optional, picked by the run's context
//!   (`:54-55`, `crate::mla_longrope`).
//! - **Widths**: `attention.key_length` is nope + rope and the converter
//!   writes no `attention.value_length`, so the value width is
//!   `n_embd / n_head`.
//! - **Tensors** (`:22-26`): `output.weight` optional, the embedding
//!   standing in for it.
//!
//! Refused by name: a `rope.scaling.*` that rescales the rotation (no
//! converter writes one), `head_count_kv` other than `head_count` (the
//! graph builds K and V for every head and aborts on the cache), and a
//! nonzero `expert_count` (the graph has no routed layer).
//!
//! Evidence: `tests/minicpm3_graphs.rs`, against libllama.

use frink_gguf::{GgufValue, TensorSource};
use frink_moe::GluAct;

use super::facts::{ArchFacts, HparamRules, ScalingFacts};
use super::ModelDef;
use crate::arch::{ArchPath, ArchProfile, ArchScope, DecoderFamily, MemoryKind, QkNormStyle};
use crate::config::RopeLayout;
use crate::mla_arch::{MlaArch, QProjRule};
use crate::rope_factors::{FactorTensors, RopeFactors};
use crate::scalar_multipliers::MultiplierDefaults;

/// The MLA engine's row.
pub const MLA: MlaArch = MlaArch {
    name: "minicpm3",
    q_proj: QProjRule::Lora,
    dense_act: GluAct::Swiglu,
    yarn: None,
    multipliers: MultiplierDefaults::MiniCpm,
    lines: "src/models/minicpm3.cpp:5,22-26,35-52,65-67",
};

pub const FACTS: ArchFacts = ArchFacts {
    scaling: ScalingFacts {
        rope_factors: RopeFactors::Applied(
            FactorTensors::LongRopePair,
            "minicpm3.cpp:54-55,165-171",
        ),
        ..ArchFacts::DEFAULT.scaling
    },
    rules: HparamRules {
        load_checks,
        required_keys: &[
            ("attention.layer_norm_rms_epsilon", "minicpm3.cpp:4"),
            ("attention.q_lora_rank", "minicpm3.cpp:5"),
            ("attention.kv_lora_rank", "minicpm3.cpp:6"),
        ],
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["minicpm3"],
    source: "src/models/minicpm3.cpp",
    profile: ArchProfile::new(
        "minicpm3",
        ArchScope::TextGeneration,
        DecoderFamily::Mla,
        MemoryKind::KvMla,
        RopeLayout::Neox,
        ArchPath::DedicatedOnly {
            reason: "MiniCPM3 is an MLA model (src/models/minicpm3.cpp:5-6,35-42) and needs the \
                     MLA engine, not generic GQA",
        },
        QkNormStyle::WholeVector,
    ),
    facts: FACTS,
    // On the MLA engine, so never audited for the generic path.
    evidence: None,
};

/// The first value of a scalar or per-layer key.
fn first(file: &dyn TensorSource, key: String) -> Option<u64> {
    match file.metadata(&key)? {
        GgufValue::Array(items) => items.first().and_then(|v| v.as_u64()),
        v => v.as_u64(),
    }
}

fn load_checks(file: &dyn TensorSource, arch: &str, _n_layers: usize) -> Option<String> {
    let heads = first(file, format!("{arch}.attention.head_count"));
    let kv = first(file, format!("{arch}.attention.head_count_kv")).or(heads);
    if kv != heads {
        return Some(format!(
            "attention.head_count_kv {kv:?} is not attention.head_count {heads:?}: \
             minicpm3.cpp:42 builds K and V for every query head, and libllama aborts on a KV \
             cache sized for fewer"
        ));
    }
    first(file, format!("{arch}.expert_count"))
        .filter(|&n| n > 0)
        .map(|n| {
            format!("`{arch}.expert_count` is {n}: minicpm3.cpp has no routed layer to run them on")
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;

    fn refusal(set: &[(&str, Option<GgufValue>)]) -> Option<String> {
        let mut keys = vec![
            ("attention.layer_norm_rms_epsilon", GgufValue::F32(1e-5)),
            ("attention.q_lora_rank", GgufValue::U32(20)),
            ("attention.kv_lora_rank", GgufValue::U32(12)),
            ("attention.head_count", GgufValue::U32(4)),
        ];
        for (k, v) in set {
            keys.retain(|(have, _)| have != k);
            keys.extend(v.clone().map(|v| (*k, v)));
        }
        let src = keys
            .into_iter()
            .fold(StubSource::with_tensors(&[]), |s, (k, v)| {
                s.with_key(&format!("minicpm3.{k}"), v)
            });
        FACTS.rules.refusal(&src, "minicpm3", 1)
    }

    #[test]
    fn what_the_graph_cannot_run_is_refused_by_name() {
        assert_eq!(refusal(&[]), None);
        let kv = |n| ("attention.head_count_kv", Some(GgufValue::U32(n)));
        assert_eq!(refusal(&[kv(4)]), None);
        assert!(refusal(&[kv(2)]).unwrap().contains("head_count_kv"));
        let experts = |n| ("expert_count", Some(GgufValue::U32(n)));
        assert_eq!(refusal(&[experts(0)]), None);
        assert!(refusal(&[experts(8)]).unwrap().contains("no routed layer"));
        for (k, line) in FACTS.rules.required_keys {
            let got = refusal(&[(k, None)]).expect(k);
            assert!(got.contains(line), "{got}");
        }
    }
}
